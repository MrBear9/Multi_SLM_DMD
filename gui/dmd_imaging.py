"""One-shot DMD imaging test on the existing live camera/display bridge."""
from PIL import Image

from .holography_hardware import CaptureTask
from ..holography.acquisition import sync_levels
from ..holography.alignment import dmd_array
from ..holography.dmd_imaging import focal_length, lens, sharpness, thumbnail, tune
from ..holography.geometry_exposure import prepare_exposure, verify_locked_exposure


class DmdImagingTask(CaptureTask):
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
        nominal = focal_length(c)
        pattern = Image.fromarray(dmd_array(c.align_dmd_width, c.align_dmd_height))
        panels = dict(dmd=pattern, slm2=Image.fromarray(lens(c, nominal)))
        if 'slm1' in self.io('panels', None):
            # HardwareBridge zero-fills the rest of the physical panel.
            panels['slm1'] = Image.new('L', (1, 1))
        self.display(**panels)

        def lock(value):
            params = self.io('parameters', (value, self.settings['ccdGainSpinBox'], False))
            if params.get('auto'):
                raise ValueError('相机无法锁定曝光。')
            return params['exposure']

        def probe(_phase, _name, value):
            actual = lock(value)
            return self.capture(actual), actual

        initial = c.exposure_for(self.settings['ccdExposureSpinBox'])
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
        dark = thumbnail(self.capture(exposure))
        self.display(dmd=pattern)
        current = nominal

        def measure(f):
            nonlocal current
            self.progress.emit(f'SLM2 微调中    焦距 {f:.3f} mm')
            if current != f:
                self.display(slm2=Image.fromarray(lens(c, f)))
                current = f
            image = thumbnail(self.capture(exposure))
            return sharpness(image, dark, c.camera_white)

        return tune(c, measure)
