"""Offline refinement of the native 8-bit alignment probe on one SLM."""
from dataclasses import replace
import json

import numpy as np
from PIL import Image
import torch

from .geometry_limits import array_axes
from .sparse import direct_phase, marker_ids, points, prepare_probe, usable_aperture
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


def regular_dark_mask(wx, wy):
    # Every x window pairs with every y window, including off-diagonal spots.
    return 1 - wy.amax(0)[:, None] * wx.amax(0)[None, :]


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
    source = probe
    probe = prepare_probe(source, shifted)
    sparse = probe.array_count != 81
    split = probe.array_mode == 'split'
    # Full joint refinement uses the whole panel; split refinement only changes
    # the complement of the *original native* direct phase (including LUT).
    pupil = probe if sparse and not split else source
    direct = direct_phase(pupil, shifted)
    seed = np.zeros(probe.shape(key), np.uint8)
    y, x = (np.array(seed.shape)-direct.shape)//2
    core = np.s_[y:y+direct.shape[0], x:x+direct.shape[1]]
    seed[core] = direct
    Image.fromarray(seed).save(root/'direct.png')
    if sparse:
        p = points(probe, shifted)
        xs, ys = p.T
    else:
        xs, ys = array_axes(probe, shifted)
    c = replace(probe, target_width_um=probe.target_width_um*9/8,
                target_height_um=probe.target_height_um*9/8).fit_grid().validate()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = OpticalModel(c).to(device).requires_grad_(False)
    control = torch.nn.Parameter(torch.from_numpy(seed).to(device, torch.float32)[None,None]/255)
    optimizer = torch.optim.Adam([control], lr=c.learning_rate)
    h, w = c.shape(key)
    if split:
        fixed = control.detach().clone()
        frozen = torch.zeros_like(control, dtype=torch.bool)
        frozen[0, 0][core] = True
        xy = model.xy[0].abs()
        outside = (xy[..., 0] > probe.target_width_um/2) | (xy[..., 1] > probe.target_height_um/2)
    pixel = getattr(c, key+'_pitch_um')
    wave_z = c.wavelength_nm * getattr(c, key+'_distance_mm')
    if sparse:
        target, wx, wy, dark = paired_target(model, p, c, usable_aperture(pupil), wave_z)
    else:
        ax, wx = axis_target(model.xy[0,0,:,0], xs, direct.shape[1]*pixel, wave_z, c.sampling_um)
        ay, wy = axis_target(model.xy[0,:,0,1], ys, direct.shape[0]*pixel, wave_z, c.sampling_um)
        target = ay[:, None] * ax
        if split:
            dark = regular_dark_mask(wx, wy)
    if split:
        outside = outside.float()*dark
        inside = dark-outside
    target = target / torch.linalg.vector_norm(target)
    best_loss = float('inf')
    for step in range(c.steps+1):
        values = torch.where(frozen, fixed, control) if split else control
        gray = model.native_gray(values, key)
        amplitude = model.propagated_field({key:gray})[0,0].abs()
        power = amplitude.square()
        # Matched spot shape and background suppression, balanced integrated
        # energy in non-overlapping windows, and power delivered to the spots.
        energy = wy @ power @ wx.T
        if sparse:
            energy = energy.diagonal()
        overlap = (amplitude*target).sum()/torch.linalg.vector_norm(amplitude).clamp_min(1e-12)
        relative_variance = energy.var(unbiased=False)/energy.mean().square().clamp_min(1e-12)
        loss = 1-overlap + .25*relative_variance
        if split:
            # Keep the black-filled reference, including its actual per-spot
            # energies. Penalize both broad light and concentrated stray peaks.
            if step == 0:
                baseline = energy.detach().clone()
                # Freezing SLM pixels does not freeze CCD spots: the outer field
                # also interferes inside each window. Preserve their intensity profiles.
                signal = 1-dark
                reference_spots = power.detach()*signal
                spot_norm = reference_spots.square().sum().clamp_min(1e-12)
                norm = power.detach().sum().clamp_min(1e-12)
                ref = torch.linalg.vector_norm(power.detach()*dark).clamp_min(1e-12)
            outer = (power*outside).sum()/norm
            inner = (power*inside).sum()/norm
            drift = ((energy-baseline)/baseline.mean().clamp_min(1e-12)).square().mean()
            profile = (power*signal-reference_spots).square().sum()/spot_norm
            loss = (loss + drift + 2*profile + 2*outer + 3*inner
                    + .2*torch.linalg.vector_norm(power*dark)/ref)
            if step == 0:
                initial_outer = float(outer.detach())
        else:
            efficiency = energy.sum()/(h*w*(pixel/c.sampling_um)**2)
            loss = loss + .25*(1-efficiency)
            if sparse:
                loss = loss + .2*torch.linalg.vector_norm(power*dark)/torch.linalg.vector_norm(power).clamp_min(1e-12)
        score = float(loss.detach())
        if not np.isfinite(score):
            raise ValueError('点阵优化出现非有限误差，请检查光路参数或降低学习率。')
        if score < best_loss and (not split or float(outer.detach()) <= initial_outer):
            if split:
                best_outer = float(outer.detach())
            best_loss, best_step = score, step
            best = gray.detach().clone()
        if step == 0:
            initial_loss = score
        if step % max(1,c.steps//100) == 0 or step == c.steps:
            label = '固定中心 · 外围优化' if split else '点阵优化'
            emit('progress', value=round(100*step/c.steps), message=f'{label} {step}/{c.steps}')
        if step < c.steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                if split and getattr(c, key+'_lut_source') != 'measured':
                    control.remainder_(1.)
                else:
                    control.clamp_(0, 1)
    phase = (best[0,0]*255).round().byte().cpu().numpy()
    Image.fromarray(phase).save(root/'optimized.png')
    result = dict(slm=key, x_um=xs.tolist(), y_um=ys.tolist(), initial_loss=initial_loss,
                  best_loss=best_loss, best_step=best_step, steps=c.steps)
    with torch.no_grad():
        simulated = model.propagated_field({key: best})[0, 0].abs().square().cpu().numpy()
    preview_image(simulated, probe).save(root/'simulation.png')
    result.update(array_mode=probe.array_mode, sampling_um=probe.sampling_um,
                  distance_mm=getattr(probe, key+'_distance_mm'), shifted=shifted,
                  count=probe.array_count, phase_shape=[h,w], core_shape=list(direct.shape))
    if sparse:
        result.update(points_um=p.tolist(), marker_ids=marker_ids(len(p)))
    if split:
        result.update(initial_outer=initial_outer, best_outer=best_outer)
    (root/'array-result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    emit('result', message=f'点阵优化完成，保留第 {best_step} 步。')
    return result, phase
