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


def paired_target(model, p, c, aperture, wave_z):
    masks, lobes = [], []
    for axis, size in enumerate(aperture):
        coord = model.xy[0, 0, :, 0] if axis == 0 else model.xy[0, :, 0, 1]
        distance = coord[None] - coord.new_tensor(p[:, axis])[:, None]
        sigma = max(.44*wave_z/size, .65*c.sampling_um)
        lobes.append(torch.exp(-distance.square()/(4*sigma**2)))
        masks.append((distance.abs() <= 2.5*sigma).float())
    if any(not mask.any(1).all() for mask in masks):
        raise ValueError('点阵超出 ASM 视野。')
    windows = masks[1].T @ masks[0]
    if windows.max() > 1:
        raise ValueError('光斑窗口重叠，请增大跨度或减少点数。')
    return lobes[1].T @ lobes[0], masks[0], masks[1], (windows == 0).float()


def preview_image(power, probe):
    """Peak-relative intensity in dB, cropped with 10% margin on each side."""
    h, w = power.shape
    def region(n, span):
        half = min(n//2, max(1, round(.6*span/probe.sampling_um)))
        return slice(n//2-half, n//2+half)
    roi = power[region(h, probe.target_height_um), region(w, probe.target_width_um)]
    db = 10*np.log10(np.maximum(roi/max(float(power.max()), 1e-12), 1e-5))
    return Image.fromarray(np.uint8(np.clip((db+45)*255/45, 0, 255)))


def optimize_array(probe, root, emit, shifted=False):
    key = probe.mode
    sparse = probe.array_count != 81
    if sparse:
        from .sparse import points, seed_phase, prepare_probe, usable_aperture, marker_ids
        probe = prepare_probe(probe, full_panel=probe.operation != 'alignment')
        p = points(probe, shifted)
        xs, ys = p.T
        Image.fromarray(seed_phase(probe, p)).save(root/'direct.png')
    else:
        check_array_sampling(probe)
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
    if sparse:
        target, wx, wy, dark = paired_target(model, p, c, usable_aperture(probe), wave_z)
    else:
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
        # energy in non-overlapping windows, and power delivered to the spots.
        energy = wy @ power @ wx.T
        if sparse:
            energy = energy.diagonal()
        overlap = (amplitude*target).sum()/torch.linalg.vector_norm(amplitude).clamp_min(1e-12)
        efficiency = energy.sum()/(h*w*(pixel/c.sampling_um)**2)
        cv2 = energy.var(unbiased=False)/energy.mean().square().clamp_min(1e-12)
        loss = 1-overlap + .25*cv2 + .25*(1-efficiency)
        if sparse:
            # Penalize concentrated stray peaks as well as total leakage.
            loss = loss + .2*torch.linalg.vector_norm(power*dark)/torch.linalg.vector_norm(power).clamp_min(1e-12)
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
    if sparse:
        with torch.no_grad():
            simulated = model.propagated_field({key: best})[0, 0].abs().square().cpu().numpy()
        preview_image(simulated, probe).save(root/'simulation.png')
        result.update(sampling_um=probe.sampling_um, distance_mm=getattr(probe, key+'_distance_mm'))
        result.update(points_um=p.tolist(), shifted=shifted, count=len(p), marker_ids=marker_ids(len(p)))
    (root/'array-result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    emit('result', message=f'点阵优化完成，保留第 {best_step} 步。')
    return result
