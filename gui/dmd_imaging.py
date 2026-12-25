"""One-shot DMD imaging test on the existing live camera/display bridge."""
from dataclasses import replace

import cv2
from PIL import Image

from .holography_hardware import CaptureTask
from ..holography.acquisition import sync_levels
from ..holography.alignment import detect_reference, dmd_array, dmd_reference_quad
from ..holography.dmd_imaging import focal_length, lens, sharpness, thumbnail, tune
from ..holography.geometry_exposure import prepare_exposure, verify_locked_exposure


class DmdImagingTask(CaptureTask):
    assisted = True
    reference = None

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
        return raw

    def run(self):
        try:
            self.result = self.scan()
        except Exception as exc:
            self.error = str(exc)

    def scan(self):
        c = self.config
        pattern = Image.fromarray(dmd_array(c.align_dmd_width, c.align_dmd_height))
        panels = {'dmd':pattern}
        for key in self.io('panels', None):
            if key in ('slm1','slm2'):
                panels[key] = Image.new('L', (1, 1))
        if self.assisted:
            nominal = focal_length(c)
            panels['slm2'] = Image.fromarray(lens(c, nominal))
        self.display(**panels)

        def lock(value):
            params = self.io('parameters', (value, self.settings['ccdGainSpinBox'], False))
            if params.get('auto'):
                raise ValueError('相机无法锁定曝光。')
            return params['exposure']

        def probe(_phase, _name, value):
            actual = lock(value)
            return self.capture(actual), actual

        initial = self.settings['ccdExposureSpinBox']
        limits = self.payload.get('exposure_range')
        if c.geometry_auto_exposure and limits:
            self.progress.emit('正在测量 DMD 点阵曝光…')
            limits = [limits[0], min(limits[1], c.capture_timeout*1e6/(c.discard_frames+3))]
            exposure = prepare_exposure(probe, [None], initial, limits, c.camera_white,
                                        c.geometry_exposure_target, {}, lambda _: None,
                                        purpose='reference', config=c)
        else:
            exposure = lock(initial)
        self.display(dmd=Image.new('L', pattern.size))
        background = self.capture(exposure)
        self.display(dmd=pattern)
        if not self.assisted:
            self.measure_reference(self.capture(exposure),background)
            return None, ''
        dark = thumbnail(background)
        current, raw = nominal, None

        def measure(f):
            nonlocal current, raw
            self.progress.emit(f'SLM2 微调中    焦距 {f:.3f} mm')
            if current != f:
                self.display(slm2=Image.fromarray(lens(c, f)))
                current = f
            raw = self.capture(exposure)
            image = thumbnail(raw)
            return sharpness(image, dark, c.camera_white)

        best,warning = tune(c, measure)
        # tune() ends with a fresh capture at the selected focus.
        try:
            self.measure_reference(raw,background)
        except (ValueError,cv2.error):
            warning = warning or '未识别完整点阵，DMD 框未更新'
        return best,warning

    def measure_reference(self, raw, background):
        probe = replace(self.config,array_count=81,geometry_search_roi={},geometry_spot_max_fwhm=0.)
        grid = detect_reference(raw,background,None,probe)
        quad = dmd_reference_quad(grid)
        if quad is None:
            raise ValueError('DMD 点阵形变过大，无法可靠估算边界。')
        self.reference = quad,grid[4,4].tolist(),list(raw.shape[:2])
