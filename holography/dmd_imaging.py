"""Standalone DMD relay test. All distances and focal lengths are in mm."""
import math

import cv2
import numpy as np

from .diagnostics import gray_channel
from .geometry_limits import LIMIT
from .probe_phase import manual_fresnel_phase


def focal_length(config):
    u, v = config.inter_slm_mm, config.slm2_distance_mm
    if not all(math.isfinite(a) and a > 0 for a in
               (u, v, config.wavelength_nm, config.slm2_pitch_um, config.focus_fine_step_mm)):
        raise ValueError('请检查两片 SLM 间距、SLM2 到 CCD 距离、波长、像素间距和精扫步长。')
    f = u*v/(u+v)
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


def thumbnail(raw):
    image = gray_channel(raw)
    scale = min(1., 2048/max(image.shape))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image.astype(np.float32)


def sharpness(image, dark, white):
    if image.shape != dark.shape:
        raise ValueError('微调期间 CCD 采集尺寸发生变化。')
    # At fixed exposure, measure energy above a fixed pedestal. Squared peaks
    # favour the bright diffraction rings of a slightly defocused binary disk.
    light = cv2.GaussianBlur(image-dark, (5, 5), 1.)
    if np.mean(image >= .99*white) >= .001:
        return 0.
    light -= .025*white
    np.maximum(light, 0, out=light)
    if not 40 <= cv2.countNonZero(light) < light.size/2:
        return 0.
    return float(light.sum())


def tune(config, measure):
    """Search close to the conjugate distance, then recheck the displayed lens."""
    nominal = focal_length(config)
    low, high = max(.95*nominal, minimum_focus(config)+1e-6), nominal*1.05
    step = nominal*.05/4
    scores = {}

    def sample(f):
        f = max(low, min(high, f))
        if f not in scores:
            scores[f] = measure(f)

    sample(nominal)
    for i in range(1, 5):
        sample(nominal-i*step)
        sample(nominal+i*step)
    best = max(scores, key=scores.get)
    fine = config.focus_fine_step_mm
    while step > fine and scores[best]:
        step = fine if step <= 2.5*fine else step/2
        sample(best-step)
        sample(best+step)
        best = max(scores, key=scores.get)

    warning = ''
    valid = [f for f, score in scores.items() if score > 0]
    if not valid:
        warning = '信号过暗或过曝，请检查光路和曝光'
    elif len(valid) < 3 or min(scores[f] for f in valid) >= .99*scores[best]:
        warning = '清晰度变化过小'
    if warning:
        best = nominal
    elif math.isclose(best, low) or math.isclose(best, high):
        warning = '最佳值在微调边界，请核对距离'
    elif not min(valid) < best < max(valid):
        warning = '有效样本不足，请核对曝光'
    verified = measure(best)
    if scores[best] and abs(verified-scores[best]) > .15*scores[best]:
        warning = '复拍清晰度变化较大，请核对曝光和光路'
    return best, warning
