"""Image fitting in physical coordinates, shared by the UI and optimizer."""
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image


def image_job(config):
    """Resolve an imported image without changing the shared optical setup."""
    if not (config.native_image or config.operation == 'direct' and config.image_region != 'configured'):
        return config
    from .direct_plan import phase_shape
    if not config.target:
        raise ValueError('请选择目标图像。')
    try:
        with Image.open(config.target) as image:
            width, height = image.size
    except OSError as exc:
        raise ValueError(f'无法读取目标图像：{config.target}') from exc
    rw, rh = (config.direct_roi_width, config.direct_roi_height) if config.image_region == 'center' else (width, height)
    if not (0 < rw <= width and 0 < rh <= height):
        raise ValueError(f'中心 ROI {rw}×{rh} 超出原图 {width}×{height}，请调整宽高。')
    if config.operation == 'direct':
        ph, pw = phase_shape(config)
        if rw > pw or rh > ph:
            raise ValueError(f'重建范围 {rw}×{rh} 超出相位面 {pw}×{ph}，请选择中心 ROI 或扩大相位面。')
        return replace(config, direct_center_roi=(rw, rh) != (pw, ph), direct_roi_width=rw, direct_roi_height=rh)
    job = replace(config, output_width=width, output_height=height)
    if job.operation == 'generate' and job.image_region == 'full':
        if not (8 <= width <= 1920 and 8 <= height <= 1080):
            raise ValueError(f'整图相位 {width}×{height} 超出 SLM 支持范围（最小 8×8，最大 1920×1080）。可选择中心 ROI 或光路设置。')
        for key in job.active_slms:
            for axis, size in (('width', width), ('height', height)):
                controls = f'{key}_controls_{axis}'
                if getattr(job, controls) == getattr(job, f'{key}_{axis}'):
                    setattr(job, controls, size)
                setattr(job, f'{key}_{axis}', size)
        job.resolve_target_size()
    return job


def image_slices(config):
    if config.native_image and config.image_region == 'center':
        from .direct_plan import center_slices
        return center_slices((config.output_height, config.output_width), (config.direct_roi_height, config.direct_roi_width))
    return slice(None), slice(None)


def prepare_target(config):
    if config.target_kind != 'file':
        # Draw in physical coordinates so line thickness has the same meaning
        # along both axes, including rectangular targets and numerical grids.
        x=((np.arange(config.output_width)+.5)/config.output_width-.5)*config.target_width_um
        y=((np.arange(config.output_height)+.5)/config.output_height-.5)*config.target_height_um
        xx,yy=np.meshgrid(x,y)
        side=min(config.target_width_um,config.target_height_um)
        half=.04*side
        if config.target_kind=='cross':
            mask=((abs(xx)<=half)&(abs(yy)<=.35*side))|((abs(yy)<=half)&(abs(xx)<=.35*side))
        elif config.target_kind=='frame':
            mask=(np.maximum(abs(xx),abs(yy))<=.35*side)&(np.maximum(abs(xx),abs(yy))>=.27*side)
        elif config.target_kind=='asymmetric':
            mask=((abs(xx+.25*side)<=half)&(abs(yy)<=.3*side))|((abs(yy-.26*side)<=half)&(abs(xx)<=.29*side))
            mask|=((xx-.25*side)**2+(yy+.25*side)**2 <= (.07*side)**2)
        else:
            raise ValueError('未知测试图案。')
        return mask.astype(np.float32)
    with Image.open(config.target) as image:
        source = np.asarray(image.convert('L'), dtype=np.float32) / 255.
    if config.native_image:
        if source.shape != (config.output_height, config.output_width):
            raise ValueError('原图尺寸已变化，请重新载入。')
        if config.image_region == 'center':
            area = image_slices(config)
            plane = np.zeros_like(source)
            plane[area] = source[area]
            return plane
        return source
    h, w = source.shape
    width, height = config.target_width_um, config.target_height_um
    nx, ny = config.output_width, config.output_height
    if config.target_fit == 'stretch':
        return cv2.resize(source, (nx, ny), interpolation=cv2.INTER_AREA)
    scale = (min if config.target_fit == 'contain' else max)(width / w, height / h)
    x = (((np.arange(nx)+.5)/nx-.5)*width / scale + (w-1)/2).astype(np.float32)
    y = (((np.arange(ny)+.5)/ny-.5)*height / scale + (h-1)/2).astype(np.float32)
    xx, yy = np.meshgrid(x, y)
    return cv2.remap(source, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
