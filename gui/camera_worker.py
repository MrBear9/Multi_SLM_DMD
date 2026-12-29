"""Camera acquisition, recording and captures owned by one worker thread."""
from __future__ import annotations

import json
import queue
import threading
import time
from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PyQt5 import QtCore

from ..devices.dvp2_camera import sdk as dvp
from ..devices.dvp2_camera import controller as camera
from ..utils.image_transforms import ImageTransform
from ..utils.camera_settings import selected_camera, camera_value
from ..devices.toupcam_camera.controller import ToupCamera
from ..holography.acquisition import white_level
from .configuration import input_path

PREVIEW_MAX_US = 100_000.


class RealCamera:
    def __init__(self, settings):
        self.settings = settings
        self.api = self.session = None
        self.identity = {}
        self.auto_exposure = False

    def open(self):
        s = self.settings
        self.api = dvp.DvpApi(input_path(s['ccdDllPathEdit']))
        devices = self.api.list_devices()
        if s['ccdCameraSpinBox'] >= len(devices):
            raise ValueError('所选 CCD 编号不存在，请先枚举设备。')
        self.identity = camera.camera_identity(devices[s['ccdCameraSpinBox']])
        self.session = dvp.CameraSession(self.api, s['ccdCameraSpinBox'])
        self.session.open()
        return self.configure_stream(s)

    def configure_stream(self, s):
        handle = self.session.handle.value
        self.session.stop()
        roi = [s[name] for name in ('ccdRoiXSpinBox', 'ccdRoiYSpinBox', 'ccdRoiWidthSpinBox', 'ccdRoiHeightSpinBox')]
        camera.configure_camera(self.api, handle, Namespace(
            load_config=None, save_config=None, target_format=s['ccdFormatComboBox'],
            auto_exposure=False, manual_exposure=False, exposure_us=None, gain=None,
            roi=roi if s['ccdRoiCheckBox'] else None, dialog=False))
        if not s['ccdRoiCheckBox']:
            dvp.check_status(self.api.dll.dvpSetRoiState(handle, False), 'disable ROI')
        self.session.start()
        self.limits = self.api.exposure_limits(handle)
        return self.parameters()

    def parameters(self):
        handle = self.session.handle.value
        self.auto_exposure = camera.get_ae_operation(self.api, handle) == dvp.AE_OP_CONTINUOUS
        return {'exposure': camera.get_exposure(self.api, handle),
                'gain': camera.get_gain(self.api, handle),
                'auto': self.auto_exposure,
                'camera': dict(self.identity), **self.limits}

    def apply(self, exposure, gain, auto):
        handle = self.session.handle.value
        dvp.check_status(self.api.dll.dvpSetAeOperation(handle, dvp.AE_OP_CONTINUOUS if auto else dvp.AE_OP_OFF), 'set auto exposure')
        self.auto_exposure = auto
        if not auto:
            dvp.check_status(self.api.dll.dvpSetExposure(handle, exposure), 'set exposure')
            dvp.check_status(self.api.dll.dvpSetAnalogGain(handle, gain), 'set gain')
        return self.parameters()

    def read(self):
        # Short SDK waits make stop/close responsive even with no incoming frames.
        frame, raw = self.session.get_frame(min(200, self.settings['ccdTimeoutSpinBox']))
        return camera.frame_to_image(frame, raw), {'frame_id': int(frame.uFrameID),
            'effective_bits': 8 + 2 * int(frame.bits),
            'exposure': float(frame.fExposure), 'gain': float(frame.fAGain),
            'camera': dict(self.identity), 'auto': self.auto_exposure}

    def close(self):
        try:
            if self.session is not None:
                self.session.close()
        finally:
            if self.api is not None:
                self.api.close()


class DemoCamera:
    """Explicit demo source; never used as an automatic hardware fallback."""
    def __init__(self, settings):
        self.settings = settings
        self.count = 0
        self.values = {'exposure': 10000.0, 'gain': 1.0, 'auto': False}

    def open(self):
        return dict(self.values)

    def apply(self, exposure, gain, auto):
        self.values = dict(exposure=exposure, gain=gain, auto=auto)
        return dict(self.values)

    def read(self):
        time.sleep(0.03)
        self.count += 1
        y, x = np.indices((480, 640))
        image = (((x + self.count * 3) // 32 + y // 32) % 2 * 160 + 30).astype(np.uint8)
        cv2.putText(image, 'DEMO - NO CAMERA', (100, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
        return image, {'frame_id': self.count, **self.values}

    def close(self):
        pass


@dataclass
class CaptureRequest:
    path: Path
    after: float
    overwrite: bool
    manifest: bool
    metadata: dict
    deadline: float
    cancelled: threading.Event = field(default_factory=threading.Event)
    discard_frames: int = 0
    measurements: Callable | None = None


def save_capture(request, image, metadata, raw=None):
    """Exclusive creation by default prevents silent loss of existing samples."""
    request.path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('PNG 编码失败。')
    with request.path.open('wb' if request.overwrite else 'xb') as handle:
        handle.write(data.tobytes())
    if request.manifest:
        entry = {**request.metadata, **metadata, 'file': request.path.name,
                 'saved_at': time.time(), 'shape': list(image.shape), 'dtype': str(image.dtype)}
        if request.measurements:
            entry.update(request.measurements(raw if raw is not None else image, metadata))
        with (request.path.parent / 'captures.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + '\n')


def meter_sample(raw, region=None):
    step = max(1,min(raw.shape[:2])//512)
    sample = raw[::step,::step]
    if sample.ndim==3:
        sample = sample[...,:3].max(axis=2)
    if region and list(raw.shape[:2])==region[0]:
        quad = np.rint(np.asarray(region[1])/step).astype(np.int32)
        mask = np.zeros(sample.shape,np.uint8)
        cv2.fillConvexPoly(mask,quad,1)
        if mask.any():
            return sample[mask>0]
    return sample.ravel()


def preview_exposure(raw, metadata, parameters, region=None):
    """Return a new manual setting only when a fresh preview needs correction."""
    exposure, gain = parameters['exposure'], parameters['gain']
    if (abs(metadata['exposure'] - exposure) > max(1., exposure * .01)
            or abs(metadata['gain'] - gain) > .01):
        return  # A frame from before the last write.
    lower, upper = parameters['exposure_range']
    minimum_gain = parameters.get('gain_range', (gain, gain))[0]
    white = white_level(255, metadata, raw)
    sample = meter_sample(raw,region)
    peak = float(np.percentile(sample,99))/white
    clipped = np.count_nonzero(sample>=.99*white)
    # Very sparse arrays need a spot meter; broad images use the upper percentile.
    if peak < .05:
        k = min(4,sample.size)
        peak = float(np.partition(sample,-k)[-k])/white
    if clipped>=max(4,.001*sample.size):
        peak = 1.
    if .52 <= peak <= .82:
        return
    if peak >= .99:
        # Clipping hides the true peak. Back off quickly for a white field.
        factor = .25 if np.count_nonzero(sample >= .99 * white) > .1 * sample.size else .65
    else:
        factor = min(3., .65 / max(peak, .01))
    # Keep live preview responsive in darkness, without amplifying sensor noise.
    target = max(lower, min(upper, PREVIEW_MAX_US, round(exposure * factor)))
    new_gain = gain
    if factor < 1 and target == lower:
        new_gain = max(minimum_gain, round(gain * exposure * factor / lower, 2))
    if target != exposure or new_gain != gain:
        return target, new_gain


class CameraWorker(QtCore.QThread):
    ready = QtCore.pyqtSignal(dict)
    parametersChanged = QtCore.pyqtSignal(dict)
    streamChanged = QtCore.pyqtSignal(dict, dict, str)
    failed = QtCore.pyqtSignal(str)
    warning = QtCore.pyqtSignal(str)
    captured = QtCore.pyqtSignal(str)
    captureFinished = QtCore.pyqtSignal(str, bool, str)
    recordingChanged = QtCore.pyqtSignal(bool, str)

    def __init__(self, settings, demo=False, backend_factory=None, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.factory = backend_factory or (DemoCamera if demo else
            ToupCamera if selected_camera(settings) == 'toupcam' else RealCamera)
        self.commands = queue.Queue()
        self.lock = threading.Lock()
        self.latest = None
        self.latest_raw = None
        self.meter_region = None
        self.transform = ImageTransform.from_settings(settings, 'ccd')

    def submit(self, action, *args):
        self.commands.put((action, args))

    def finish_capture(self, request, success, message=''):
        self.captureFinished.emit(request.metadata.get('capture_id', ''), success, message)

    def take_latest(self):
        with self.lock:
            latest, self.latest = self.latest, None
            self.latest_raw = None
        return latest

    def take_latest_with_raw(self):
        """Drain one matched preview/raw pair; arrays are owned and never reused."""
        with self.lock:
            latest, raw = self.latest, self.latest_raw
            self.latest = self.latest_raw = None
        return None if latest is None else (*latest, raw)

    def switch_stream(self, backend, changes, previous, preview_auto):
        """Keep the device handle and restore the previous mode if the SDK rejects a change."""
        def start(settings):
            mode = backend.configure_stream(settings)
            exposure, gain = previous['exposure'], previous['gain']
            if preview_auto:
                lo, hi = mode['exposure_range']
                exposure = max(lo, min(hi, exposure))
                lo, hi = mode.get('gain_range', (gain, gain))
                gain = max(lo, min(hi, gain))
            result = backend.apply(exposure, gain, previous['auto'])
            # Some drivers accept a mode but fail on the first read. Verify
            # delivery before committing the new mode or clearing the old ROI.
            deadline = time.monotonic() + max(2., result['exposure'] * 3e-6 + 1.)
            while not self.isInterruptionRequested():
                try:
                    backend.read()
                    break
                except TimeoutError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('未收到新模式下的相机帧。')
            backend.settings = settings
            return result

        try:
            params = start({**backend.settings, **changes})
            error = ''
        except Exception as exc:
            error = f'CCD 输出切换失败，已恢复原设置。{exc}'
            changes = {}
            try:
                params = start(backend.settings)
            except Exception as rollback:
                raise RuntimeError(f'CCD 输出切换失败（{exc}），恢复采集失败（{rollback}）。') from rollback
        with self.lock:
            self.latest = self.latest_raw = None
        self.streamChanged.emit(changes, {**params, 'auto': preview_auto or params['auto']}, error)
        return params

    def run(self):
        backend = None
        recorder = camera.VideoRecorder(20, 'MJPG')
        pending = []
        calibration_batches = []
        recording_path = None
        last_frame_at = last_warning_at = time.monotonic()
        last_video_at = 0.0
        current_image = None
        current_raw = current_metadata = None
        try:
            backend = self.factory(self.settings)
            parameters = backend.open()
            preview_auto = False
            next_meter = 0.
            fps_start, fps_count, measured_fps = time.monotonic(), 0, None
            if self.isInterruptionRequested():
                return
            self.ready.emit(parameters)
            while not self.isInterruptionRequested():
                while True:
                    try:
                        action, args = self.commands.get_nowait()
                    except queue.Empty:
                        break
                    if action == 'stream':
                        if recorder.active or pending or calibration_batches:
                            self.streamChanged.emit({}, {**parameters, 'auto': preview_auto or parameters['auto']},
                                                    '采集任务尚未结束，请稍后切换 CCD 输出。')
                            continue
                        parameters = self.switch_stream(backend, args[0], parameters, preview_auto)
                        current_raw = current_image = current_metadata = None
                        fps_start, fps_count, measured_fps = time.monotonic(), 0, None
                        next_meter = 0.
                        continue
                    try:
                        if action == 'parameters':
                            exposure, gain, auto = args
                            preview_auto = False
                            limits = parameters.get('exposure_range')
                            software = auto and bool(limits) and 0 < limits[0] <= limits[1]
                            if software:
                                exposure = max(limits[0], min(exposure, limits[1], PREVIEW_MAX_US))
                                if parameters.get('gain_range'):
                                    low, high = parameters['gain_range']
                                    gain = max(low, min(gain, high))
                            # Only one controller may drive the sensor at a time.
                            parameters = backend.apply(exposure, gain, auto and not software)
                            preview_auto = software and not parameters['auto']
                            next_meter = 0.
                            self.parametersChanged.emit({**parameters, 'auto': preview_auto or parameters['auto']})
                        elif action == 'calibration_parameters':
                            preview_auto = False
                            request, exposure, gain, auto = args
                            try:
                                parameters = request.result = backend.apply(exposure, gain, auto)
                                self.parametersChanged.emit(request.result)
                            except Exception as exc:
                                request.error = str(exc)
                            finally:
                                request.event.set()
                        elif action == 'calibration_capture':
                            calibration_batches.append(args[0])
                        elif action == 'cancel_calibration':
                            for batch in calibration_batches:
                                batch.fail('标定采集已取消。')
                            calibration_batches.clear()
                        elif action == 'capture':
                            pending.append(args[0])
                        elif action == 'cancel_captures':
                            pending.clear()
                        elif action == 'transform':
                            transform = args[0]
                            if not isinstance(transform, ImageTransform):
                                raise TypeError('CCD 图像变换参数无效。')
                            if transform == self.transform:
                                continue
                            if recorder.active:
                                raise RuntimeError('请先停止录像，再调整 CCD 旋转或翻转。')
                            # Prepare before replacing state. A queued record_start
                            # must see the new dimensions even before the next read.
                            transformed = (transform.apply_array(current_raw)
                                           if current_raw is not None else None)
                            self.transform = transform
                            current_image = transformed
                            if current_metadata is not None:
                                current_metadata = {**current_metadata,
                                                    'image_transform': transform.as_dict()}
                                with self.lock:
                                    self.latest = (current_image, current_metadata)
                                    self.latest_raw = current_raw
                            if pending:
                                pending.clear()
                                self.warning.emit('CCD 图像方向已更改，待处理的采集已取消，请重新采集。')
                        elif action == 'record_start':
                            if current_image is None:
                                raise RuntimeError('尚未收到相机帧。')
                            path, fps = args
                            path.parent.mkdir(parents=True, exist_ok=True)
                            # Reserve the filename before OpenCV opens it.
                            with path.open('xb'):
                                pass
                            recorder.fps = fps
                            recorder.white_level = white_level(255, current_metadata, current_image)
                            try:
                                recorder.start(path, current_image)
                            except Exception:
                                path.unlink(missing_ok=True)
                                raise
                            recording_path = path
                            self.recordingChanged.emit(True, str(path))
                        elif action == 'record_stop':
                            recorder.stop()
                            self.recordingChanged.emit(False, str(recording_path or ''))
                            recording_path = None
                    except Exception as exc:
                        if action == 'parameters':
                            self.parametersChanged.emit(parameters)
                        self.warning.emit(str(exc))
                        if action.startswith('record_'):
                            self.recordingChanged.emit(recorder.active, str(recording_path or ''))
                now = time.monotonic()
                pending[:] = [request for request in pending if not request.cancelled.is_set()]
                if hasattr(backend, 'ensure_fresh'):
                    barriers = [request.after for request in (*pending, *calibration_batches)
                                if request.after <= now]
                    if barriers:
                        backend.ensure_fresh(max(barriers))
                read_started = time.monotonic()
                try:
                    raw_image, raw_metadata = backend.read()
                except TimeoutError:
                    now = time.monotonic()
                    for batch in calibration_batches[:]:
                        if now > batch.deadline or batch.cancelled:
                            batch.fail('标定采集超时或已取消。')
                            calibration_batches.remove(batch)
                    if now - last_frame_at >= camera_value(self.settings, 'TimeoutSpinBox', 500) / 1000 and now - last_warning_at >= 2:
                        self.warning.emit('CCD 取帧超时，正在等待下一帧。')
                        last_warning_at = now
                    for request in pending[:]:
                        if now > request.deadline:
                            pending.remove(request)
                            message = f'采集超时，未保存：{request.path.name}'
                            self.warning.emit(message)
                            self.finish_capture(request, False, message)
                    continue
                # Preserve camera pixel values and channel ordering. Preview,
                # PNG captures and AVI recording all consume this same result.
                current_raw = np.array(raw_image, copy=True, order='C')
                image = current_raw if self.transform.is_identity else self.transform.apply_array(current_raw)
                current_image = image
                last_frame_at = time.monotonic()
                metadata = {**raw_metadata,
                            'received_at_monotonic': last_frame_at,'read_started_at_monotonic':read_started,
                            'raw_shape': list(current_raw.shape),
                            'image_transform': self.transform.as_dict()}
                fps_count += 1
                if last_frame_at - fps_start >= 1.:
                    measured_fps = fps_count / (last_frame_at - fps_start)
                    fps_start, fps_count = last_frame_at, 0
                if (metadata.get('acquisition_fps') or 0) <= 0:
                    metadata['acquisition_fps'] = measured_fps
                if preview_auto:
                    metadata['auto'] = True
                    if last_frame_at >= next_meter and not calibration_batches:
                        next_meter = last_frame_at + .15
                        try:
                            change = preview_exposure(current_raw, metadata, parameters,self.meter_region)
                            if change:
                                parameters = backend.apply(*change, False)
                        except Exception as exc:
                            preview_auto = False
                            self.parametersChanged.emit(parameters)
                            self.warning.emit(f'CCD 自动曝光已停止：{exc}')
                current_metadata = metadata
                for batch in calibration_batches[:]:
                    calibration_metadata = {**metadata, 'calibration_raw': True,
                        'image_transform': ImageTransform().as_dict(),
                        'preview_image_transform': self.transform.as_dict(),
                        'read_started_at_monotonic': read_started}
                    batch.offer(current_raw, calibration_metadata, read_started, last_frame_at)
                    if batch.event.is_set():
                        calibration_batches.remove(batch)
                with self.lock:
                    self.latest = (image, metadata)
                    self.latest_raw = current_raw
                if recorder.active and last_frame_at - last_video_at >= 1 / recorder.fps:
                    recorder.write(image)
                    last_video_at = last_frame_at
                for request in pending[:]:
                    if request.cancelled.is_set():
                        pending.remove(request)
                        continue
                    if read_started >= request.after:
                        # A frame already exposing when the pattern settled can
                        # still arrive on the next SDK read. Skip it for synchronized captures.
                        if request.discard_frames > 0 and last_frame_at <= request.deadline:
                            request.discard_frames -= 1
                            continue
                        pending.remove(request)
                        try:
                            if last_frame_at > request.deadline:
                                raise TimeoutError(f'采集窗口已过期：{request.path.name}')
                            locked = request.metadata.get('locked_exposure_us')
                            if locked is not None and (metadata.get('auto') or
                                    abs(metadata['exposure']-locked)>max(1.,locked*.01)):
                                raise ValueError('批采曝光已变化，本张未保存。')
                            save_capture(request, image, metadata, current_raw)
                            self.captured.emit(str(request.path))
                            self.finish_capture(request, True)
                        except Exception as exc:
                            self.warning.emit(str(exc))
                            self.finish_capture(request, False, str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            for batch in calibration_batches:
                batch.fail('相机已关闭。')
            try:
                try:
                    recorder.stop()
                    self.recordingChanged.emit(False, str(recording_path or ''))
                finally:
                    if backend is not None:
                        backend.close()
            except Exception as exc:
                self.warning.emit(f'相机关闭失败：{exc}')
