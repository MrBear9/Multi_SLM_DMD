"""Direct-SGD settings shared with the GUI without loading PyTorch."""
from decimal import Decimal
from itertools import product
import math
import sys


def factors(text, label):
    tokens = str(text).replace('，', ',').split(',')
    values = []
    for token in tokens:
        token = token.strip()
        value = int(token) if token.isascii() and token.isdecimal() else 0
        if value < 1 or (label == 'K' and value > 4) or value in values:
            allowed = '1～4 的整数' if label == 'K' else '正整数'
            raise ValueError(f'{label} 请填写{allowed}，多值用逗号分隔且不能重复。')
        values.append(value)
    return values


def phase_shape(config):
    return (1080, 1920) if config.direct_full_panel else config.shape(config.mode)


def effective_pitch(config, result=None):
    """Sampling of the reconstructed plane after P cropping and K averaging, in µm."""
    pitch = (result or {}).get('effective_pitch_um')
    if pitch is None:
        if config.direct_scan and config.direct_start_um != config.direct_stop_um:
            raise ValueError('多间距扫描没有唯一的训练框，请选择单组 result.json。')
        pitch = config.direct_start_um if config.direct_scan else getattr(config,config.mode+'_pitch_um')
    if type(pitch) not in (float,int) or not math.isfinite(pitch) or pitch <= 0:
        raise ValueError('重建平面采样间距无效。')
    return pitch


def training_shape(config):
    if config.direct_center_roi and (config.direct_full_panel or config.image_region != 'configured'):
        roi = config.direct_roi_height, config.direct_roi_width
        if any(type(r) is not int or not 1 <= r <= s for r,s in zip(roi,phase_shape(config))):
            raise ValueError('中心 ROI 必须在 1920×1080 相位范围内。')
        return roi
    return phase_shape(config)


def center_slices(shape, roi):
    if len(roi) != 2 or any(type(r) is not int or not 0 < r <= s for r,s in zip(roi,shape)):
        raise ValueError('训练 ROI 超出参考图像。')
    return tuple(slice((s-r)//2, (s-r)//2+r) for s,r in zip(shape,roi))


def sweep(config):
    if config.mode not in ('slm1', 'slm2'):
        raise ValueError('Direct-SGD 请选择单片 SLM。')
    hardware_pitch = getattr(config, config.mode + '_pitch_um')
    start = stop = hardware_pitch
    step = 1
    if config.direct_scan:
        start, stop, step = config.direct_start_um, config.direct_stop_um, config.direct_step_um
    if not all(math.isfinite(v) and v > 0 for v in
               (start, stop, step, hardware_pitch, config.direct_distance_mm, config.wavelength_nm)):
        raise ValueError('像素间距、扫描步长、波长和传播距离必须为有限正数。')
    if stop < start:
        raise ValueError('截止间距应大于或等于起始间距。')
    if not 1 <= config.direct_steps <= 20000 or type(config.direct_steps) is not int:
        raise ValueError('Direct-SGD 步数须为 1～20000 的整数。')
    if not 0 <= config.direct_seed <= 2**31-1 or type(config.direct_seed) is not int:
        raise ValueError('随机种子超出范围。')
    h, w = phase_shape(config)
    if not (type(h) is int and type(w) is int and 8 <= h <= 1080 and 8 <= w <= 1920):
        raise ValueError('相位尺寸超出所选 SLM 面板。')
    training_shape(config)
    lo, hi, delta = (Decimal(str(v)) for v in (start, stop, step))
    count = int((hi-lo)//delta) + 1
    ps, ks = factors(config.direct_padding, 'P'), factors(config.direct_supersampling, 'K')
    if h * w * (max(ps) * max(ks))**2 * 8 > sys.maxsize:
        raise ValueError('FFT 复数数组超出可寻址范围，请减小 P、K 或有效区域。')
    if config.direct_kernel not in ('legacy', 'fftfreq', 'both'):
        raise ValueError('请选择有效的角谱传播方法。')
    kernels = ('legacy', 'fftfreq') if config.direct_kernel == 'both' else (config.direct_kernel,)
    runs = ((lo + i*delta, p, k, kernel) for i in range(count)
            for p, k, kernel in product(ps, ks, kernels))
    return count*len(ps)*len(ks)*len(kernels), runs


def target_amplitude(path, shape, roi=None, *, legacy_center=True):
    import numpy as np
    from PIL import Image

    height, width = shape if roi is None else roi
    region = center_slices(shape,(height,width))
    with Image.open(path) as source:
        if source.width < width or source.height < height:
            raise ValueError(f'原始目标图至少需要 {width}×{height} px，请减小训练 ROI 或选择更大的图像。')
        x = (source.width - width + int(legacy_center and source.width % 2 == 0)) // 2
        y = (source.height - height + int(legacy_center and source.height % 2 == 0)) // 2
        green = np.asarray(source.crop((x,y,x+width,y+height)).convert('RGB'),
                           dtype=np.float32)[:, :, 1] / 255
    amplitude = np.sqrt(np.where(green <= .04045, green / 12.92, ((green+.055)/1.055)**2.4))
    if amplitude.shape == shape:
        return amplitude
    plane = np.zeros(shape, np.float32)
    plane[region] = amplitude
    return plane


def direct_target(path, config):
    return target_amplitude(path,phase_shape(config),training_shape(config),
                            legacy_center=config.image_region == 'configured')
