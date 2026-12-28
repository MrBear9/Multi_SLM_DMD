"""Standalone DMD relay test. All distances and focal lengths are in mm."""
import math

import cv2
import numpy as np

from .diagnostics import gray_channel
from .sparse import points
from .sparse_matching import match_layout
from .geometry_limits import LIMIT, probe_aperture
from .probe_phase import manual_fresnel_phase


def conjugate_focus(config):
    u, v = config.inter_slm_mm, config.slm2_distance_mm
    if not all(math.isfinite(a) and a > 0 for a in
               (u, v, config.wavelength_nm, config.slm2_pitch_um, config.focus_fine_step_mm)):
        raise ValueError('请检查两片 SLM 间距、SLM2 到 CCD 距离、波长、像素间距和精扫步长。')
    return u*v/(u+v)


def imaging_probe(config, display=None):
    if display:
        # Keep the same sampled pupil for all focal lengths in this sweep.
        nearest = conjugate_focus(config)*(1-config.focus_range_percent/100)
        side = int(2*(LIMIT-1e-6)*config.wavelength_nm*nearest/config.slm2_pitch_um**2)+1
        if side<8:
            raise ValueError('DMD 辅助透镜在扫描下限的可采样口径不足。')
        from dataclasses import replace
        return replace(config,slm2_width=min(side,display['width']),slm2_height=min(side,display['height']))
    return probe_aperture(config, .95*conjugate_focus(config), on_axis=True)


def focal_length(config):
    f = conjugate_focus(config)
    minimum = minimum_focus(config)
    if f <= minimum:
        raise ValueError(f'SLM2 理论焦距 {f:.3f} mm 超出采样带宽，当前有效口径需要焦距大于 {minimum:.3f} mm。')
    return f


def minimum_focus(config):
    return (max(config.shape('slm2'))-1)*config.slm2_pitch_um**2/(2*config.wavelength_nm*LIMIT)


def lens(config, f):
    # The first 2π ring has radius sqrt(2 λ f). nm × mm gives µm².
    period = math.sqrt(2*config.wavelength_nm*f)/config.slm2_pitch_um
    return manual_fresnel_phase(config, period)


def reference_span(width,height):
    return [.72*(width-1), .72*(height-1)]


def reference_pattern(probe, shifted=False):
    w, h = probe.align_dmd_width, probe.align_dmd_height
    image = np.zeros((h,w), np.uint8)
    xy = points(probe,shifted)
    # Admit more light, leaving a dark gap even between the closest corner markers.
    distances = np.linalg.norm(xy[:,None]-xy,axis=2)
    np.fill_diagonal(distances,np.inf)
    radius = min(.007*min(w,h), .30*distances.min())
    for center in xy + [(w-1)/2,(h-1)/2]:
        cv2.circle(image, tuple(np.rint(16*center).astype(int)), max(1,round(radius*16)),255,-1,shift=4)
    return image


def match_reference(probe, raw, dark):
    """Centroids of separated disk images, in original CCD pixels."""
    signal = gray_channel(raw).astype(np.float32) - gray_channel(dark)
    # Spot count is fixed while sensor resolution and the dark margin vary.
    rank = min(signal.size,4*probe.array_count)
    peak = float(np.partition(signal.ravel(),-rank)[-rank])
    if peak <= 0:
        raise ValueError('DMD 点阵对比度不足。')
    mask = np.uint8(signal > max(.22*peak,1))
    _,labels,stats,centers = cv2.connectedComponentsWithStats(mask)
    area = stats[1:,cv2.CC_STAT_AREA]
    w,h = stats[1:,2:4].T
    keep = (area >= 4) & (area <= signal.size/(4*probe.array_count)) & (np.maximum(w,h) <= 3*np.minimum(w,h))
    selected = np.flatnonzero(keep)
    selected = selected[np.argsort(-area[selected])[:3*probe.array_count]]
    if len(selected) < .75*probe.array_count:
        raise ValueError('DMD 可分辨的独立光斑不足。')
    xy = centers[1:][selected].copy()
    for i,index in enumerate(selected):
        x,y,width,height,_ = stats[index+1]
        area = np.s_[y:y+height,x:x+width]
        weights = np.where(labels[area] == index+1,signal[area],0)
        m = cv2.moments(weights)
        if m['m00'] > 0:
            xy[i] = x+m['m10']/m['m00'], y+m['m01']/m['m00']
    result = match_layout(probe,xy)
    if result[1].max() > probe.geometry_tolerance:
        raise ValueError('DMD 点阵配对误差超限。')
    return result


def tune(config, measure):
    """Search close to the conjugate distance, then recheck the displayed lens."""
    nominal = focal_length(config)
    extent = nominal*config.focus_range_percent/100
    lower_bound = max(nominal-extent, minimum_focus(config)+1e-6)
    upper_bound = nominal+extent
    low, high = lower_bound,upper_bound
    step = min(config.focus_coarse_step_mm, .5, (min(nominal*1.05,high)-max(nominal*.95,low))/4)
    if step <= 0:
        raise ValueError("SLM2 没有可扫描的焦距范围。")
    scores = {}

    def sample(f):
        f = max(low, min(high, f))
        if f not in scores:
            scores[f] = measure(f)

    sample(nominal)
    for i in range(1, math.ceil(max(nominal-low, high-nominal)/step)+1):
        sample(nominal-i*step)
        if scores[nominal]==0 and max(scores.values())>0:
            break
        sample(nominal+i*step)
        if max(scores.values())>0 and min(scores.values()) < .995*max(scores.values()):
            break
    best = max(scores, key=scores.get)
    # From the first observable slope, walk locally; stop crossing the
    # theoretical focus to test an increasingly distant, defocused lens.
    while scores[best] > 0:
        previous = best
        sample(best-step)
        sample(best+step)
        best = max(scores,key=scores.get)
        if best == previous:
            break
    fine = config.focus_fine_step_mm
    while step > fine and scores[best]:
        step = fine if step <= 2.5*fine else step/2
        sample(best-step)
        sample(best+step)
        best = max(scores, key=scores.get)

    warning = ''
    valid = [f for f, score in scores.items() if score > 0]
    if not valid:
        warning = '未识别可靠的非对称点阵，请检查光路和曝光'
    elif len(valid) < 3 or min(scores[f] for f in valid) >= .99*scores[best]:
        warning = '清晰度变化过小'
    if not warning and (math.isclose(best, low) or math.isclose(best, high)):
        warning = '最佳值在微调边界，请核对距离'
    elif not warning and not min(valid) < best < max(valid):
        warning = '有效样本不足，请核对曝光'
    verified = measure(best)
    if scores[best] and abs(verified-scores[best]) > .15*scores[best]:
        warning = '复拍清晰度变化较大，请核对曝光和光路'
    return best, warning


def scan_reference(probe, background, acquire, samples):
    """Return only a focus and mapping confirmed by a displaced asymmetric array."""
    from .focus_scan import concentration
    from .geometry import project
    match = None

    def measure(f):
        nonlocal match
        raw = acquire(f, False)
        match = None
        row = dict(focal_length_mm=f)
        samples.append(row)
        try:
            result = match_reference(probe, raw, background)
            _, errors, ids, xy, _ = result
            row.update(matched=len(ids), max_error_px=float(errors.max()))
            row['concentration'] = concentration(raw, background, xy.copy(), track_white=probe.camera_white)
            match = result
            return row['concentration']*len(ids)/probe.array_count
        except (ValueError, cv2.error) as exc:
            row['error'] = str(exc)
        return 0.

    best, warning = tune(probe, measure)
    if warning or match is None:
        return best, warning or '最佳焦距复拍未识别', None
    matrix = match[0]
    try:
        _, _, ids, xy, _ = match_reference(probe, acquire(best, True), background)
        if np.linalg.norm(project(matrix,points(probe,True)[ids])-xy,axis=1).max() > probe.geometry_tolerance:
            raise ValueError('位移复拍误差超限')
    except (ValueError,cv2.error) as exc:
        warning = f'DMD 方向复核失败：{exc}'
    if not measure(best) or warning:
        return best, warning or '返回最佳焦距后点阵丢失', None
    _, _, ids, xy, _ = match
    if np.linalg.norm(project(matrix,points(probe)[ids])-xy,axis=1).max() > probe.geometry_tolerance:
        return best,'复拍点阵发生移动',None
    return best,'',match
