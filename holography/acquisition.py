"""Thread-safe raw-camera batches, isolated from preview refresh and transforms."""
from dataclasses import dataclass, field
import threading

import numpy as np


def white_level(white, camera, raw=None):
    """Resolve the camera range independently of the scene brightness."""
    if not isinstance(camera, dict):
        camera = {}
    geometry = camera.get('geometry') or camera.get('camera_geometry') or {}
    bits = camera.get('effective_bits') or geometry.get('effective_bits')
    if not isinstance(bits, (int, np.integer)) or not 8 <= bits <= 16:
        if raw is None or raw.dtype.kind != 'u' or raw.dtype.itemsize not in (1, 2):
            return white
        bits = raw.dtype.itemsize * 8
    maximum = float((1 << int(bits))-1)
    return maximum if white in (255, 65535) or white > maximum else white


def camera_levels(dark, old, camera, raw=None):
    """Keep a configured black offset at the same fraction of the original range."""
    white = white_level(old, camera, raw)
    if white != old and 0 < dark < old:
        dark *= white / old
    return dark, white


def sync_levels(config, camera, raw=None):
    config.camera_dark, config.camera_white = camera_levels(
        config.camera_dark, config.camera_white, camera, raw)


def load_capture(response, config, *related):
    """Use the same range for preflight, detection and any derived probe configs."""
    raw = np.load(response['path'], allow_pickle=False)
    sync_levels(config, response, raw)
    for probe in related:
        probe.camera_dark, probe.camera_white = config.camera_dark, config.camera_white
    return raw


@dataclass
class FrameBatch:
    after: float
    deadline: float
    count: int
    discard: int
    event: threading.Event = field(default_factory=threading.Event)
    frames: list = field(default_factory=list)
    metadata: list = field(default_factory=list)
    error: str = ''
    last_id: object = None
    cancelled: bool = False

    def fail(self, message):
        self.error = message
        self.event.set()

    def offer(self, image, metadata, read_started, now):
        if self.event.is_set():
            return
        if self.cancelled:
            self.fail('标定采集已取消。')
            return
        if now > self.deadline:
            self.fail('标定等待新相机帧超时。')
            return
        if read_started < self.after:
            return
        frame_id = metadata.get('frame_id')
        if frame_id is not None and frame_id == self.last_id:
            return
        self.last_id = frame_id
        if self.discard:
            self.discard -= 1
            return
        if self.frames and image.shape != self.frames[0].shape:
            self.fail('标定过程中相机图像尺寸发生变化。')
            return
        if self.frames and (image.dtype != self.frames[0].dtype or
                            metadata.get('effective_bits') != self.metadata[0].get('effective_bits')):
            self.fail('采集期间相机位深发生变化，请重新采集。')
            return
        self.frames.append(np.array(image, copy=True))
        self.metadata.append(dict(metadata))
        if len(self.frames) >= self.count:
            self.event.set()

    def result(self, config=None, probe_roi=None):
        if self.error:
            raise RuntimeError(self.error)
        if not self.event.is_set() or len(self.frames) != self.count:
            raise RuntimeError('相机批次尚未采集完成。')
        first = self.frames[0]
        if config is not None:
            from .spot_detection import search_rect
            lut = config.operation == 'lut'
            roi = config.lut_roi if lut else probe_roi
            if roi is None and config.operation == 'geometry':
                roi = config.geometry_search_roi
            x,y,w,h = search_rect(roi, first.shape)
            white = white_level(config.camera_white, self.metadata[0], first)
            threshold = white * (.995 if lut and probe_roi is None else .99)
            for frame, meta in zip(self.frames, self.metadata):
                sample = frame[y:y+h,x:x+w]
                if sample.ndim == 3:
                    sample = sample.max(axis=2) if lut else sample[...,1]
                meta['saturated_fraction'] = float(np.mean(sample >= threshold))
                meta['saturation_threshold'] = threshold
            # A clipped exposure probe must reach the controller unattenuated.
            # Actual measurements always retain their requested frame average.
            if probe_roi is not None:
                worst = max(range(self.count),key=lambda i:self.metadata[i]['saturated_fraction'])
                if self.metadata[worst]['saturated_fraction'] >= .001:
                    self.metadata[worst]['exposure_probe'] = True
                    return self.frames[worst], self.metadata
        if self.count == 1:
            return first, self.metadata
        # Avoid stacking a second full copy of the camera burst in memory.
        total = np.zeros_like(first, dtype=np.float32)
        for frame in self.frames:
            total += frame
        total /= self.count
        return np.rint(total, out=total).astype(first.dtype), self.metadata

