"""Main-thread display and camera transactions shared with the external worker."""
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from uuid import uuid4

from PIL import Image
from PyQt5 import QtCore, QtWidgets

from ..holography.acquisition import FrameBatch
from ..utils.image_transforms import ImageTransform
from .configuration import PANEL_FIELDS, pil_image_qimage

@dataclass
class Request:
    action: str
    payload: object
    event: threading.Event = field(default_factory=threading.Event)
    result: object = None
    error: str = ''


class CaptureTask(QtCore.QThread):
    requested = QtCore.pyqtSignal(object)
    progress = QtCore.pyqtSignal(str)

    def __init__(self, config, root, settings, payload, parent):
        super().__init__(parent)
        self.config, self.root, self.settings = config, root, settings
        self.payload = payload
        self.result = None
        self.error = ''

    def io(self, action, payload):
        request = Request(action, payload)
        self.requested.emit(request)
        deadline = time.monotonic() + self.config.capture_timeout + 10
        while not request.event.wait(.05):
            if self.isInterruptionRequested() and action != 'restore_parameters':
                raise InterruptedError('自动标定已取消。')
            if time.monotonic() > deadline:
                raise TimeoutError(f'硬件操作等待超时：{action}')
        if request.error:
            raise RuntimeError(request.error)
        if action == 'capture':
            batch = request.result
            while not batch.event.wait(.05):
                if self.isInterruptionRequested() or time.monotonic() > batch.deadline:
                    batch.cancelled = True
                    raise InterruptedError('标定采集已取消。') if self.isInterruptionRequested() else TimeoutError('标定取帧超时。')
            image, metadata = batch.result(self.config, self.payload.get('probe_roi'))
            return image, metadata, batch.frames
        return request.result


class HardwareBridge(QtCore.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.directory = self.task = None

    def dispatch(self, request):
        window = self.window
        try:
            if self.task is None or (self.task.isInterruptionRequested() and request.action != 'restore_parameters'):
                raise InterruptedError('标定已取消。')
            if request.action == 'display':
                paths, values = request.payload
                prepared = {}
                cfg = self.task.config
                aligning = getattr(cfg, 'operation', '') == 'alignment'
                for key, path in paths.items():
                    device = window.devices[key]
                    transform = ImageTransform.from_settings(values, key)
                    with Image.open(path) as source:
                        width, height = device.display.width, device.display.height
                        if aligning and key == 'dmd' and source.getextrema() == (255, 255):
                            # Uniform illumination has no target ROI, orientation or offset.
                            canvas = Image.new('L', (width, height), 255)
                            prepared[key] = canvas, pil_image_qimage(canvas)
                            continue
                        with transform.apply_pil(source) as oriented:
                            x = (width - oriented.width) // 2 + values.get(key + 'OffsetXSpinBox', 0)
                            y = (height - oriented.height) // 2 + values.get(key + 'OffsetYSpinBox', 0)
                            allow_clip = key in ('slm1', 'slm2') and aligning
                            # Only the optimized surround may be cropped on a translated panel.
                            if (getattr(cfg,'array_mode',None) == 'split' and key in cfg.active_slms
                                    and (aligning or (cfg.operation == 'geometry' and cfg.geometry_method == 'dot_array'))
                                    and source.size == cfg.array_shape(key)[::-1]):
                                cw, ch = transform.output_size(cfg.shape(key)[::-1])
                                cx, cy = x+(oriented.width-cw)//2, y+(oriented.height-ch)//2
                                if cx < 0 or cy < 0 or cx+cw > width or cy+ch > height:
                                    raise ValueError(f'{key} 偏移会裁掉分区点阵的中心有效区。')
                                allow_clip = True
                            if not allow_clip and (x < 0 or y < 0 or x + oriented.width > width or y + oriented.height > height):
                                raise ValueError(f'{key} 标定图案或搜索偏移超出面板，未发送图案。')
                            canvas = Image.new('L', (width, height), 0)
                            canvas.paste(oriented, (x, y))
                            prepared[key] = (canvas, pil_image_qimage(oriented))
                for key, (canvas, preview) in prepared.items():
                    file = Path(self.directory.name) / (uuid4().hex + '.png')
                    canvas.save(file)
                    full_preview = pil_image_qimage(canvas)
                    canvas.close()
                    settings = dict(values)
                    settings.update({key + 'RotationSpinBox': 0,
                        key + 'HorizontalFlipCheckBox': False, key + 'VerticalFlipCheckBox': False,
                        'dmdPixelModeComboBox': '保持原图'})
                    settings.update({key + suffix: 0 for suffix in PANEL_FIELDS})
                    window.devices[key].show(file, settings, calibration=True)
                    window.source_images[key], window.images[key] = preview, full_preview
                    window.refresh_preview(key)
                    getattr(window, key + 'FrameInfoLabel').setText('自动标定：' + Path(paths[key]).name)
                # SDK may retain the most recent path; keep recent files and
                # tolerate locked files until disconnect / final cleanup.
                files = sorted(Path(self.directory.name).glob('*.png'), key=lambda p: p.stat().st_mtime)
                for old in files[:-9]:
                    try:
                        old.unlink()
                    except OSError:
                        pass
            elif request.action == 'capture':
                config = request.payload
                now = time.monotonic()
                batch = FrameBatch(now + config.settle_seconds, now + config.capture_timeout + config.settle_seconds,
                                   config.average_frames, config.discard_frames)
                window.camera.submit('calibration_capture', batch)
                request.result = batch
            elif request.action in ('parameters', 'restore_parameters'):
                if window.camera is None or not window.camera.isRunning():
                    raise RuntimeError('相机已停止。')
                window.camera.submit('calibration_parameters', request, *request.payload)
                return  # The acquisition thread acknowledges actual SDK values.
            elif request.action == 'panels':
                request.result = {key: (device.display.width, device.display.height)
                                  for key, device in window.devices.items()}
            elif request.action == 'imaging_state':
                window.holography.update_imaging(self.task,diagnostic=request.payload)
            else:
                raise ValueError('未知标定硬件操作。')
        except Exception as exc:
            request.error = str(exc)
        request.event.set()

    def restore(self, values):
        window = self.window
        prepared = {key: window.inputs.prepare_index(key, window.indices[key], values)[0]
                    for key in window.devices if window.paths[key] and key not in window.inputs.tests}
        for key, frame in prepared.items():
            window.devices[key].show(window.paths[key][window.indices[key]], values)
            window.publish_frame(key, frame)
        for key in window.devices:
            if key not in prepared:
                window.inputs.restore_display(key, values)
        for key in ('dmd', 'slm1', 'slm2'):
            for suffix in ('RotationSpinBox', 'HorizontalFlipCheckBox', 'VerticalFlipCheckBox', *PANEL_FIELDS):
                control = getattr(window, key + suffix, None)
                if control is None:
                    continue
                with QtCore.QSignalBlocker(control):
                    if isinstance(control, QtWidgets.QCheckBox):
                        control.setChecked(values[key + suffix])
                    else:
                        control.setValue(values[key + suffix])
        window.settings = dict(values)
        window.sync_transform_values()

