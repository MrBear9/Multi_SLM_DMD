"""Image-guided exposure preparation, locked before geometric measurements."""
import json
import cv2
import numpy as np
from .acquisition import white_level
from .diagnostics import gray_channel
from .spot_detection import locate_spot, search_rect


class ExposureNotReady(ValueError):
    """Light level can change while the operator is adjusting the optical path."""


def brightness(raw, white, roi=None, *, dark=0., lut=False, bright_pixels=1):
    x,y,w,h=search_rect(roi,raw.shape)
    image=raw[y:y+h,x:x+w]
    if lut and image.ndim == 3:
        image = image.max(axis=2)
    else:
        image = gray_channel(image)
    maximum = float(image.max())
    if not 0 <= dark < white or not np.isfinite(image).all() or maximum>white*1.01:
        raise ValueError(f'自动曝光：原始峰值 {maximum:g}，黑白电平 {dark:g}～{white:g}，请检查相机有效位深和采集值。')
    # Use a neighbourhood for the signal peak, but never smooth away clipping.
    smooth = cv2.GaussianBlur(image.astype(np.float32,copy=False),(3,3),.6)
    if bright_pixels > 1:
        ranked = smooth.ravel()
        rank = min(bright_pixels,ranked.size)
        ranked.partition(-rank)
        peak = float(ranked[-rank])
    else:
        peak = float(smooth.max())
    peak = min(peak,maximum)
    return max(0., (peak-dark)/(white-dark)), float(np.mean(image>=white*.99))


def prepare_exposure(capture, phases, current, limits, white, target, roi, record, *, purpose=None, dark=0., config=None, dark_phase=None):
    if not limits or len(limits)<2 or not 0<limits[0]<=limits[1]:
        raise ValueError('自动准备曝光需要 SDK 提供曝光范围；当前相机请使用手动曝光。')
    lower,upper=map(float,limits[:2])
    # Very long exposures cannot finish the existing capture transaction.
    exposure=float(np.clip(current,lower,upper));stable=0
    bright_count = max(4,(config.array_count or 25) if config else 25)
    for iteration in range(14):
        metrics=[];actual=[]
        for index,phase in enumerate(phases):
            name = f'exposure_{iteration:02d}_{index:02d}'
            background = None
            if dark_phase is not None:
                background,bg_exposure = capture(dark_phase,name+'_dark',exposure)
                verify_locked_exposure(exposure,bg_exposure)
            raw,readback=capture(phase,f'exposure_{iteration:02d}_{index:02d}',exposure)
            # The first capture can resolve a missing SDK depth and rescale black.
            if config is not None:
                white, dark = config.camera_white, config.camera_dark
            white = white_level(white, {}, raw)
            # A single glint can exceed every DMD spot. Meter a small group of
            # bright pixels while still counting clipping on the unfiltered image.
            peak,saturated=brightness(raw,white,roi,dark=dark,lut=purpose=='lut',
                                      bright_pixels=25 if purpose=='reference' else 1)
            metric = dict(saturated_fraction=saturated)
            if background is not None:
                signal = gray_channel(raw).astype(np.float32)-gray_channel(background)
                filtered = cv2.GaussianBlur(signal,(3,3),.6).ravel()
                rank = min(filtered.size,bright_count)
                filtered.partition(-rank)
                contrast = max(0.,float(filtered[-rank])/white)
                # Reserve headroom in a foggy frame even when nominal focus is weak.
                metric.update(signal_fraction=contrast,raw_peak_fraction=peak)
                peak = max(contrast,peak*target/.82)
                if np.count_nonzero(gray_channel(raw)>=.99*white)>=bright_count:
                    peak = max(peak,.99)
            metric['peak_fraction'] = peak
            metrics.append(metric)
            if readback is None:
                raise ValueError('未收到实际曝光读回值，请核对采集程序。')
            actual.append(float(readback))
        tolerance = max(1., exposure*.01)
        if (not np.isfinite(actual).all() or min(actual)<=0 or max(actual)-min(actual)>tolerance
                or max(abs(value-exposure) for value in actual)>tolerance):
            raise ValueError('自动曝光准备期间相机曝光读回不稳定。')
        exposure=float(np.mean(actual))
        peak=max(m['peak_fraction'] for m in metrics)
        saturated=max(m['saturated_fraction'] for m in metrics)
        at_floor = exposure <= lower + max(.01, lower*.001)
        clipped = saturated >= .001
        acceptable=target*.85<=peak<=min(.92,target*1.15) and not clipped
        # A bright but unsaturated frame can still be measured at the SDK limit.
        # Only dot positioning may tolerate isolated clipped cores.
        floor_ok = (at_floor and peak >= target*.85 and
                    ((purpose == 'array' and saturated < .001) or
                     (purpose in ('lut', 'reference') and saturated == 0)))
        stable = stable+1 if acceptable or floor_ok else 0
        record({'iteration':iteration,'exposure_us':exposure,'white_level':white,'black_level':dark,
                'probes':metrics,'stable_count':stable,'at_minimum':at_floor})
        if stable>=2:
            return exposure
        if acceptable or floor_ok:
            continue
        factor=float(np.clip(target/max(peak,.001),.25,4.))
        if clipped:factor=min(factor,.7)
        # ToupTek sets exposure in whole microseconds. Never retry the same rounded value.
        proposed=float(np.clip(exposure*factor,lower,upper))
        if round(proposed) == round(exposure) and proposed != exposure:
            proposed=float(np.clip(round(exposure)+np.sign(proposed-exposure),lower,upper))
        if abs(proposed-exposure)<.01:
            if (peak > min(.92,target*1.15) or clipped) and proposed == lower:
                raise ExposureNotReady(f'已到最低曝光 {exposure:g} μs，峰值 {peak:.1%}，近饱和占比 {saturated:.3%}，请降低增益或衰减入射光。')
            raise ExposureNotReady('自动曝光已到相机允许范围仍未达到亮度目标；请检查光源/衰减或使用手动曝光。')
        exposure=proposed
    raise ExposureNotReady('自动曝光在限定次数内未稳定；采集记录已保留，请检查光源稳定性或使用手动曝光。')


def lock_array_exposure(config, job, folder, capture, patterns, emit, *, dark_phase=None):
    """Probe and lock once per measurement stage, before collecting its data."""
    lut = config.operation == 'lut'
    reference = config.operation == 'alignment' and config.mode == 'dual'
    if not (config.lut_auto_exposure if lut else config.geometry_auto_exposure):
        return None
    camera = (job.get('hardware') or {}).get('camera',{})
    limits = camera.get('exposure_range')
    if lut and not limits:
        emit('log', message='相机未提供曝光范围，LUT 沿用固定曝光，仍检查条纹饱和。')
        return None
    if limits:
        ceiling = config.capture_timeout*1e6/(config.average_frames+config.discard_frames+2)
        limits = [limits[0], min(limits[1], ceiling)]
    records = []
    def record(item):
        records.append(item)
        peak = max(m['peak_fraction'] for m in item['probes'])
        clipped = max(m['saturated_fraction'] for m in item['probes'])
        note = '（已到最低曝光）' if item['at_minimum'] else ''
        emit('log', message=f"预检 {item['exposure_us']:g} μs{note}，峰值 {peak:.1%}，近饱和 {clipped:.3%}。")
        (folder/'exposure_preparation.json').write_text(json.dumps(records,indent=2), encoding='utf-8')
    roi = config.lut_roi if lut else {} if reference else config.geometry_search_roi
    exposure = prepare_exposure(capture, patterns,
        camera['exposure'], limits,
        config.camera_white,.65 if lut else config.geometry_exposure_target,roi,
        record, purpose='lut' if lut else 'reference' if reference else 'array', config=config,dark_phase=dark_phase)
    label = 'LUT' if lut else 'DMD 辅助成像基准' if reference else config.mode.upper()+' 点阵'
    emit('log',message=f'{label}锁定曝光 {exposure:g} μs。')
    return exposure


def verify_locked_exposure(requested, actual):
    if requested is not None and (actual is None or not np.isfinite(actual)
                                  or abs(actual-requested)>max(1.,requested*.01)):
        raise ValueError('测量期间曝光发生变化，请重新测量。')


class ArrayFrame:
    """Crop only for detection. Always export centers in full raw camera pixels."""
    def __init__(self, raw, background, folder, config):
        image = gray_channel(raw)
        if image.shape != gray_channel(background).shape or not np.isfinite(image).all():
            raise ValueError('点阵帧无效或背景尺寸已变化。')
        x,y,w,h = search_rect(config.geometry_search_roi, image.shape)
        self.origin = np.array([x,y])
        self.raw = image[y:y+h,x:x+w]
        self.background = gray_channel(background)[y:y+h,x:x+w]
        self.config = config
        self.folder = folder
        self.white = config.camera_white
        if image.max() > self.white*1.01 or (np.issubdtype(image.dtype,np.integer)
                                             and self.white > np.iinfo(image.dtype).max):
            raise ValueError('请核对 CCD 位深及白电平设置。')
        self.report = dict(roi_xywh=[x,y,w,h],peak=float(self.raw.max()),
                           saturated_pixels=int((self.raw>=self.white*.99).sum()),
                           recovered=0,rejected=0)

    def refine(self, center, radius):
        # Do not accept a flat plateau as a centroid. Reuse the spot detector's
        # wing coverage, fit residual and stability checks on clipped cores.
        x,y = np.rint(center).astype(int)
        def region(r):
            return np.s_[max(0,y-r):y+r+1, max(0,x-r):x+r+1]
        core = region(radius)
        clipped = self.raw[core] >= self.white*.99
        if not clipped.any():
            return center
        # A single clipped sample in a narrow spot still has measurable wings.
        # Require a supported core and an independent, consistent wing centroid.
        if clipped.sum() == 1 and clipped.shape == (2*radius+1, 2*radius+1):
            patch = self.raw[core].astype(float)-self.background[core]
            signal = patch-np.median(np.r_[patch[0],patch[-1],patch[1:-1,0],patch[1:-1,-1]])
            wings = np.maximum(signal-.15*signal.max(),0.)
            wings[clipped] = 0.
            wy,wx = np.nonzero(wings)
            if len(wx)>=4 and wx.min()<radius<wx.max() and wy.min()<radius<wy.max():
                centroid = np.average(np.column_stack((wx,wy)),axis=0,weights=wings[wy,wx])+[x-radius,y-radius]
                if np.linalg.norm(centroid-center) <= min(1.,self.config.geometry_spot_stability):
                    self.report['recovered'] += 1
                    return centroid
        area = region(2*radius+4)
        try:
            xy = locate_spot(self.raw[area], self.background[area], self.white,
                             max_fwhm=self.config.geometry_spot_max_fwhm or 2*radius,
                             stability=self.config.geometry_spot_stability)
            fitted = np.array(xy) + [area[1].start,area[0].start]
            if np.linalg.norm(fitted-center) <= radius:
                self.report['recovered'] += 1
                return fitted
        except ValueError:
            pass
        self.report['rejected'] += 1
        return None

    def save(self):
        (self.folder/'quality.json').write_text(json.dumps(self.report,indent=2),encoding='utf-8')
