"""One-shot DMD imaging test on the existing live camera/display bridge."""
from dataclasses import replace

import numpy as np
from PIL import Image

from .holography_hardware import CaptureTask
from ..holography.acquisition import sync_levels
from ..holography.geometry import project, roi_info
from ..holography.dmd_imaging import focal_length, lens, reference_pattern, reference_span, scan_reference
from ..holography.geometry_exposure import prepare_exposure, verify_locked_exposure


class DmdImagingTask(CaptureTask):
    mapping = None
    matched_ids = None
    reference = None
    centers = None
    packet = None

    def display(self, **images):
        paths = {}
        for key, image in images.items():
            path = self.root/(key+'_imaging.bmp')
            image.save(path)
            paths[key] = path
        self.io('display', (paths, self.settings))

    def capture(self, exposure):
        raw, metadata, _ = self.io('capture', self.config)
        frame = metadata[0]
        if frame.get('auto'):
            raise ValueError('辅助成像期间未锁定曝光。')
        verify_locked_exposure(exposure, frame.get('exposure', exposure))
        if abs(frame.get('gain', self.settings['ccdGainSpinBox']) - self.settings['ccdGainSpinBox']) > .01:
            raise ValueError('辅助成像期间相机增益发生变化。')
        sync_levels(self.config, frame, raw)
        # A single-frame batch owns its pixels. Keep the final verification frame for export.
        self.packet = raw, frame
        return raw

    def run(self):
        try:
            self.result = self.scan()
        except Exception as exc:
            self.error = str(exc)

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

        def lock(value):
            params = self.io('parameters', (value, self.settings['ccdGainSpinBox'], False))
            if params.get('auto'):
                raise ValueError('相机无法锁定曝光。')
            return params['exposure']

        def trial(_phase, _name, value):
            actual = lock(value)
            return self.capture(actual), actual

        initial = self.settings['ccdExposureSpinBox']
        limits = self.payload.get('exposure_range')
        if c.geometry_auto_exposure and limits:
            self.progress.emit('正在测量 DMD 点阵曝光…')
            limits = [limits[0], min(limits[1], c.capture_timeout*1e6/(c.discard_frames+3))]
            exposure = prepare_exposure(trial, [None], initial, limits, c.camera_white,
                                        c.geometry_exposure_target, {}, lambda _: None,
                                        purpose='reference', config=c)
        else:
            exposure = lock(initial)
        self.display(dmd=Image.new('L', pattern.size))
        background = self.capture(exposure)
        self.display(dmd=pattern)
        current = nominal
        last_shifted = False
        def acquire(f, shifted):
            nonlocal current, last_shifted
            self.progress.emit(f'SLM2 微调中    焦距 {f:.3f} mm')
            if current != f:
                self.display(slm2=Image.fromarray(lens(c, f)))
                current = f
            if last_shifted != shifted:
                self.display(dmd=Image.fromarray(reference_pattern(probe, shifted)))
                last_shifted = shifted
            return self.capture(exposure)

        best,warning,result = scan_reference(probe, background, acquire, self.samples)
        if result is not None:
            matrix, _, ids, xy, _ = result
            target = replace(probe,target_width_um=c.reference_width,target_height_um=c.reference_height)
            shape = list(self.packet[0].shape[:2])
            self.reference = roi_info(matrix,target,shape)['quad'],project(matrix,[[0,0]])[0].tolist(),shape
            self.mapping = matrix.tolist()
            self.centers = xy.tolist()
            self.matched_ids = (ids+1).tolist()
        return best,warning
