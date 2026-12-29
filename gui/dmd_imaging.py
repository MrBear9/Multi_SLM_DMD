"""DMD imaging and exposure tests on the live camera/display bridge."""
from dataclasses import replace

import numpy as np
from PIL import Image
from PyQt5 import QtCore

from .holography_hardware import CaptureTask
from ..holography.acquisition import sync_levels
from ..holography.geometry import project, roi_info
from ..holography.dmd_imaging import (confirm_reference, focal_length, lens, match_reference, paired_reference,
                                     reference_pattern, reference_span, scan_reference)
from ..holography.focus_scan import concentration, focus_changed
from ..holography.geometry_exposure import ExposureNotReady, prepare_exposure, verify_locked_exposure


class ReferenceExposureTask(CaptureTask):
    def display(self, **images):
        paths = {}
        for key, image in images.items():
            path = self.root/(key+'_imaging.bmp')
            image.save(path)
            paths[key] = path
        self.io('display', (paths, self.settings))

    def capture(self, exposure, watch=None):
        raw, metadata, _ = self.io('capture', watch or self.config)
        frame = metadata[0]
        if frame.get('auto'):
            raise ValueError('参考帧采集时相机未锁定曝光。')
        verify_locked_exposure(exposure, frame.get('exposure', exposure))
        if abs(frame.get('gain', self.settings['ccdGainSpinBox']) - self.settings['ccdGainSpinBox']) > .01:
            raise ValueError('参考帧采集时相机增益发生变化。')
        sync_levels(self.config, frame, raw)
        # A single-frame batch owns its pixels. Keep the final verification frame for export.
        if watch is None:
            self.packet = raw, frame
        return raw

    def run(self):
        try:
            self.result = self.scan()
        except Exception as exc:
            self.error = str(exc)

    def lock(self,value):
        params = self.io('parameters',(value,self.settings['ccdGainSpinBox'],False))
        if params.get('auto'):
            raise ValueError('相机无法锁定曝光。')
        return params['exposure']

    def scan(self):
        from .camera_worker import meter_sample
        value = self.lock(self.settings['ccdExposureSpinBox'])
        size = self.payload.get('reference_size')
        if not size:
            return value
        black,white = (Image.new('L',size,level) for level in (0,255))
        region = self.payload.get('region')
        low,high = self.payload['exposure_range']
        high = min(high,self.config.capture_timeout*1e6/4)
        for _ in range(8):
            self.display(dmd=black)
            dark = meter_sample(self.capture(value),region).astype(np.float32)
            self.display(dmd=white)
            bright = meter_sample(self.capture(value),region).astype(np.float32)
            scale = self.config.camera_white
            signal = float(np.percentile(bright-dark,95))/scale
            ceiling = float(np.percentile(bright,99.9))/scale
            # Use the available signal, stopping short of clipping the white reference.
            factor = min(.60/max(signal,.001),.86/max(ceiling,.001))
            if .88 <= factor <= 1.15:
                if signal < .015:
                    raise ValueError('黑白参考在测光区域内对比不足，请检查照明或 ROI。')
                return value
            proposed = round(np.clip(value*np.clip(factor,.3,3.),low,high))
            if abs(proposed-value)<1:
                if signal>=.015 and ceiling<.98:
                    return value
                raise ValueError('黑白参考测光已达曝光限值，请检查照明或 ROI。')
            value = self.lock(proposed)
        raise ValueError('黑白参考测光未稳定，请检查光路。')


class DmdImagingTask(ReferenceExposureTask):
    preview_pair = QtCore.pyqtSignal(object, object, object)
    mapping = None
    matched_ids = None
    reference = None
    centers = None
    packet = None

    def scan(self):
        c = self.config
        self.samples = []
        width,height = reference_span(c.align_dmd_width,c.align_dmd_height)
        probe = replace(c,target_width_um=width, target_height_um=height,
                        geometry_mapping='affine')
        pattern = Image.fromarray(reference_pattern(probe))
        panels = {'dmd':pattern}
        for key in self.io('panels', None):
            if key in ('slm1','slm2'):
                panels[key] = Image.new('L', (1, 1))
        nominal = focal_length(c)
        panels['slm2'] = Image.fromarray(lens(c, nominal))
        self.display(**panels)

        dark = Image.new('L', pattern.size)
        def trial(image, _name, value):
            actual = self.lock(value)
            self.display(dmd=image)
            return self.capture(actual), actual

        initial = self.settings['ccdExposureSpinBox']
        limits = self.payload.get('exposure_range')
        exposure = initial
        def meter():
            nonlocal exposure
            self.progress.emit('正在测量 DMD 点阵曝光…')
            exposure = prepare_exposure(trial, [pattern], exposure, limits, c.camera_white,
                                        c.geometry_exposure_target, {}, lambda _: None,
                                        purpose='reference', config=c,dark_phase=dark)
        automatic = bool(c.geometry_auto_exposure and limits)
        if automatic:
            limits = [limits[0], min(limits[1], c.capture_timeout*1e6/(c.discard_frames+3))]
        else:
            exposure = self.lock(initial)
        moved = Image.fromarray(reference_pattern(probe, True))
        current = nominal
        background = None
        def acquire(f, shifted):
            nonlocal current,background
            self.progress.emit(f'SLM2 微调中    焦距 {f:.3f} mm')
            if current != f:
                self.display(slm2=Image.fromarray(lens(c, f)))
                current = f
            dark_metadata = None
            def pair():
                nonlocal dark_metadata
                self.display(dmd=dark)
                bg = self.capture(exposure)
                dark_metadata = self.packet[1]
                self.display(dmd=moved if shifted else pattern)
                raw = self.capture(exposure)
                probe.camera_white,probe.camera_dark = c.camera_white,c.camera_dark
                return raw,bg
            raw,background = paired_reference(pair,c.camera_white)
            if not shifted:
                self.preview_pair.emit(self.packet,background,dark_metadata)
            return raw,background

        best = self.payload.get('dmd_focus_hint_mm')
        watch = replace(c,settle_seconds=.12,discard_frames=0)
        result = None
        need_meter = automatic
        while not self.isInterruptionRequested():
            if result is None:
                self.samples = []
                try:
                    if need_meter:
                        meter()
                    best,warning,result = scan_reference(probe,acquire,self.samples,best,meter if automatic else None)
                except ExposureNotReady as exc:
                    warning = str(exc)
                if result is None:
                    self.result = (current,warning)
                    self.reference = None
                    self.io('imaging_state',bool(self.samples and self.packet))
                    if self.samples and not any(row.get('concentration',0)>0 for row in self.samples):
                        best = nominal+c.dmd_focus_coarse_step_mm/2 if current == nominal else nominal
                    need_meter = automatic
                    self.msleep(350)
                    continue
            self.result = best,''
            matrix, _, ids, xy, _ = result
            target = replace(probe,target_width_um=c.reference_width,target_height_um=c.reference_height)
            shape = list(self.packet[0].shape[:2])
            self.reference = roi_info(matrix,target,shape)['quad'],project(matrix,[[0,0]])[0].tolist(),shape
            self.mapping = matrix.tolist()
            self.centers = xy.tolist()
            self.matched_ids = (ids+1).tolist()
            score = concentration(self.packet[0],background,xy.copy(),track_white=c.camera_white)
            self.io('imaging_state',None)
            changed = 0
            while changed < 5 and not self.isInterruptionRequested():
                raw = self.capture(exposure,watch)
                changed = changed+1 if focus_changed(raw,background,xy,c.camera_white,score) else 0
            if self.isInterruptionRequested():
                return
            self.result = best,'点阵持续变化，正在复核'
            self.io('imaging_state',None)
            result = None
            # A lateral shift can be re-registered without changing the lens.
            try:
                match = match_reference(probe,raw,background)
                current_score = concentration(raw,background,match[3].copy(),track_white=c.camera_white)
                if abs(current_score-score) <= .12*score:
                    _,_,result = confirm_reference(probe,acquire,best,match,score)
            except ValueError:
                pass
            need_meter = False
