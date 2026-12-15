"""Image-guided exposure preparation, locked before geometric measurements."""
import json
import cv2
import numpy as np
from .diagnostics import gray_channel
from .spot_detection import locate_spot, search_rect


def brightness(raw, white, roi=None):
    image=gray_channel(raw).astype(np.float32)
    if not np.isfinite(image).all() or image.max()>white*1.01:
        raise ValueError('自动曝光：采集值无效或相机白电平不匹配。')
    x,y,w,h=search_rect(roi,image.shape)
    image=image[y:y+h,x:x+w]
    # Suppress isolated defective pixels, but retain small real focal spots.
    peak=float(cv2.GaussianBlur(image,(3,3),.6).max())/white
    return peak,float(np.mean(image>=white*.99))


def prepare_exposure(capture, phases, current, limits, white, target, roi, record):
    if not limits or len(limits)<2 or not 0<limits[0]<=limits[1]:
        raise ValueError('自动准备曝光需要 SDK 提供曝光范围；当前相机请使用手动曝光。')
    lower,upper=map(float,limits[:2])
    # Very long exposures cannot finish the existing capture transaction.
    exposure=float(np.clip(current,lower,upper));stable=0
    for iteration in range(14):
        metrics=[];actual=[]
        for index,phase in enumerate(phases):
            raw,readback=capture(phase,f'exposure_{iteration:02d}_{index:02d}',exposure)
            peak,saturated=brightness(raw,white,roi)
            metrics.append({'peak_fraction':peak,'saturated_fraction':saturated})
            if readback is None:
                raise ValueError('未收到实际曝光读回值，请核对采集程序。')
            actual.append(float(readback))
        if not np.isfinite(actual).all() or min(actual)<=0 or max(actual)-min(actual)>max(1.,exposure*.01):
            raise ValueError('自动曝光准备期间相机曝光读回不稳定。')
        exposure=float(np.mean(actual))
        peak=max(m['peak_fraction'] for m in metrics)
        saturated=max(m['saturated_fraction'] for m in metrics)
        acceptable=target*.85<=peak<=min(.92,target*1.15) and saturated<.001
        stable=stable+1 if acceptable else 0
        record({'iteration':iteration,'exposure_us':exposure,'probes':metrics,'stable_count':stable})
        if stable>=2:
            return exposure
        if acceptable:
            continue
        factor=float(np.clip(target/max(peak,.001),.25,4.))
        if saturated>=.001:factor=min(factor,.7)
        proposed=float(np.clip(exposure*factor,lower,upper))
        if abs(proposed-exposure)<max(.01,exposure*.001):
            if (peak > min(.92,target*1.15) or saturated >= .001) and proposed == lower:
                raise ValueError(f'已到最低曝光 {exposure:g} μs，峰值仍为满量程的 {peak:.1%}，请降低入射光强或增加衰减。')
            raise ValueError('自动曝光已到相机允许范围仍未达到亮度目标；请检查光源/衰减或使用手动曝光。')
        exposure=proposed
    raise ValueError('自动曝光在限定次数内未稳定；采集记录已保留，请检查光源稳定性或使用手动曝光。')


def lock_array_exposure(config, job, folder, capture, patterns, emit):
    """Probe before measurement only. Always capture a new background after locking."""
    if not config.geometry_auto_exposure:
        return None
    camera = (job.get('hardware') or {}).get('camera',{})
    limits = camera.get('exposure_range')
    if limits:
        ceiling = config.capture_timeout*1e6/(config.average_frames+config.discard_frames+2)
        limits = [limits[0], min(limits[1], ceiling)]
    records = []
    def record(item):
        records.append(item)
        (folder/'exposure_preparation.json').write_text(json.dumps(records,indent=2), encoding='utf-8')
    exposure = prepare_exposure(capture, patterns,
        config.exposure_for(camera.get('exposure',config.geometry_exposure_us)), limits,
        config.camera_white,config.geometry_exposure_target,config.geometry_search_roi,record)
    emit('log',message=f'点阵锁定曝光 {exposure:g} μs，重新采集同曝光背景。')
    return exposure


def verify_locked_exposure(requested, actual):
    if requested is not None and (actual is None or not np.isfinite(actual)
                                  or abs(actual-requested)>max(1.,requested*.01)):
        raise ValueError('点阵采集期间曝光发生变化，请重新测量。')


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
        if self.raw[region(radius)].max() < self.white*.99:
            return center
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
