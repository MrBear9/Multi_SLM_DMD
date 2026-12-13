"""Offline refinement of the native 8-bit alignment probe on one SLM."""
from dataclasses import replace
import json

import numpy as np
from PIL import Image
import torch

from .geometry_limits import array_axes, check_array_sampling
from .optics import OpticalModel


def axis_target(coords, centers, aperture_um, wave_z, pitch):
    distance = coords[None, :] - coords.new_tensor(centers)[:, None]
    spacing = float(centers[1] - centers[0])
    if spacing < 3 * pitch:
        raise ValueError('ASM 网格采样过粗，无法区分相邻点，请减小该层的数值采样间距。')
    # Gaussian intensity approximating the central diffraction lobe of a
    # rectangular aperture; keep a resolved width at the numerical pitch.
    sigma = max(.44 * wave_z / aperture_um, .65 * pitch)
    amplitude = torch.exp(-distance.square() / (4*sigma**2)).sum(0)
    windows = distance.abs() <= min(2.5*sigma, .45*spacing)
    if not windows.any(dim=1).all():
        raise ValueError('定位点超出计算范围，请核对点阵跨度与采样间距。')
    return amplitude, windows.float()


def optimize_array(probe, root, emit):
    check_array_sampling(probe)
    key = probe.mode
    xs, ys = array_axes(probe)
    # Outer centers sit at the probe boundaries. Reserve half a cell beyond
    # them without changing the physical target positions or the direct seed.
    c = replace(probe, target_width_um=probe.target_width_um*9/8,
                target_height_um=probe.target_height_um*9/8).fit_grid().validate()
    with Image.open(root/'direct.png') as image:
        if image.mode != 'L' or image.size != c.shape(key)[::-1]:
            raise ValueError('初始点阵必须为当前 SLM 有效尺寸的 8 位相位图。')
        seed = np.array(image)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = OpticalModel(c).to(device).requires_grad_(False)
    control = torch.nn.Parameter(torch.from_numpy(seed).to(device, torch.float32)[None,None]/255)
    optimizer = torch.optim.Adam([control], lr=c.learning_rate)
    h, w = c.shape(key)
    pixel = getattr(c, key+'_pitch_um')
    wave_z = c.wavelength_nm * getattr(c, key+'_distance_mm')
    ax, wx = axis_target(model.xy[0,0,:,0], xs, w*pixel, wave_z, c.sampling_um)
    ay, wy = axis_target(model.xy[0,:,0,1], ys, h*pixel, wave_z, c.sampling_um)
    target = ay[:, None] * ax
    target = target / torch.linalg.vector_norm(target)
    best_loss = float('inf')
    for step in range(c.steps+1):
        gray = model.native_gray(control, key)
        amplitude = model.propagated_field({key:gray})[0,0].abs()
        power = amplitude.square()
        # Matched spot shape and background suppression, balanced integrated
        # energy in 81 non-overlapping windows, and power delivered to the spots.
        energy = wy @ power @ wx.T
        overlap = (amplitude*target).sum()/torch.linalg.vector_norm(amplitude).clamp_min(1e-12)
        efficiency = energy.sum()/(h*w*(pixel/c.sampling_um)**2)
        cv2 = energy.var(unbiased=False)/energy.mean().square().clamp_min(1e-12)
        loss = 1-overlap + .25*cv2 + .25*(1-efficiency)
        score = float(loss.detach())
        if not np.isfinite(score):
            raise ValueError('点阵优化出现非有限误差，请检查光路参数或降低学习率。')
        if score < best_loss:
            best_loss, best_step = score, step
            best = gray.detach().clone()
        if step == 0:
            initial_loss = score
        if step % max(1,c.steps//100) == 0 or step == c.steps:
            emit('progress', value=round(100*step/c.steps), message=f'点阵优化 {step}/{c.steps}')
        if step < c.steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                control.clamp_(0, 1)
    Image.fromarray((best[0,0]*255).round().byte().cpu().numpy()).save(root/'optimized.png')
    result = dict(slm=key, x_um=xs.tolist(), y_um=ys.tolist(), initial_loss=initial_loss,
                  best_loss=best_loss, best_step=best_step, steps=c.steps)
    (root/'array-result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    emit('result', message=f'点阵优化完成，保留第 {best_step} 步。')
    return result
