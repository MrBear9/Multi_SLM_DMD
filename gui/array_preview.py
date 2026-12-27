"""Read-only CCD array preview. Never queue frames behind a running detection."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import time

import numpy as np
from PyQt5 import QtCore, QtGui


def preview_white(ui, metadata, raw=None):
    from ..holography.acquisition import white_level
    return white_level(ui.camera_white.value() if ui else 255, metadata, raw)


def recognize(raw, config, measurement=None):
    from ..holography.array_detection import candidates, regular_grid
    from ..holography.geometry import fit_mapping, project
    from ..holography.sparse_matching import match_layout

    # No reference capture or file output during live viewing.
    camera = candidates(raw, None, None, config)
    if config.array_count == 81:
        xy = regular_grid(camera).reshape(-1, 2)
        ids = np.arange(len(xy))
        grid = np.indices((9, 9)).reshape(2, -1).T[:, ::-1]
        matrix = fit_mapping(grid, xy, 'affine')
        errors = np.linalg.norm(project(matrix, grid)-xy, axis=1)
    else:
        _, errors, ids, xy, _ = match_layout(config, camera)
    over = errors > config.geometry_tolerance
    if measurement is not None:
        measurement.update(array_count=config.array_count, centers_ccd_px=xy.tolist(),
                           matched_ids=(ids+1).tolist(), max_error_px=float(errors.max()),
                           within_tolerance=not over.any())
        middle = xy[ids == config.array_count//2]
        if len(middle):
            measurement['center_ccd_px'] = middle[0].tolist()
    dots = [(x, y, bad) for (x, y), bad in zip(xy, over)]
    text = f'{len(xy)}/{config.array_count} 点 · 最大偏差 {errors.max():.2f} px'
    if over.any():
        text += f' · {over.sum()} 点超限'
    return dots, text


def draw_dots(painter, dots, radius=4.):
    if not dots:
        return
    painter.save()
    transform = painter.worldTransform()
    painter.resetTransform()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setBrush(QtCore.Qt.NoBrush)
    for x, y, bad in dots:
        painter.setPen(QtGui.QPen(QtGui.QColor('#ff9933' if bad else '#35f596'), 1.5))
        painter.drawEllipse(transform.map(QtCore.QPointF(x+.5, y+.5)), radius, radius)
    painter.restore()


class ArrayPreview:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ccd-array')
        self.probes = {}
        self.pending = None
        self.reset()

    def reset(self):
        self.key = None
        self.dots = []
        self.status = self.summary = ''
        self.next_sample = 0.
        self.generation = object()

    def active_probe(self, w):
        probes = [(key, path, c) for key, (path, c) in self.probes.items()
                  if key in w.devices and w.inputs.tests.get(key, (None, None))[1] == path]
        if len(probes) != 1 or w.holography.hardware_active:
            return
        owner, path, probe = probes[0]
        ui = w.holography.dialog
        from .holography_window import OPERATIONS, CONTROLS
        mapping = CONTROLS['geometry_mapping'][1][ui.geometryMappingComboBox.currentIndex()]
        limit = ui.geometry_spot_max_fwhm.value()
        aligning = OPERATIONS[ui.operation.currentIndex()] == 'alignment'
        tol = (ui.align_tolerance_px if aligning else ui.geometryToleranceSpinBox).value()
        return owner, path, probe, dict(geometry_search_roi=ui.settings.search_roi, geometry_tolerance=tol,
                                        geometry_mapping=mapping, geometry_spot_max_fwhm=limit,
                                        camera_white=ui.camera_white.value())

    def update(self, w, raw, metadata):
        active = self.active_probe(w)
        if raw is None or not active:
            if self.key is not None:
                self.reset()
            return
        owner, path, probe, options = active
        options['camera_white'] = preview_white(w.holography.dialog, metadata, raw)
        key = (owner, path, raw.shape, raw.dtype, options)
        if key != self.key:
            self.reset()
            self.key = key
            self.status = self.summary = ' · 正在识别点阵'
        if self.pending is not None:
            future, generation, frame_id = self.pending
            if not future.done():
                return
            self.pending = None
            if self.generation is generation:
                try:
                    self.dots, text = future.result()
                    self.summary = f' · {len(self.dots)}/{probe.array_count} 点'
                    bad = sum(d[2] for d in self.dots)
                    if bad:
                        self.summary += f' · {bad} 超限'
                except Exception as exc:
                    self.dots, text = [], str(exc)
                    self.summary = ' · 点阵未匹配'
                self.status = f' · 点阵帧 {frame_id} · {text}'
        now = time.monotonic()
        if now >= self.next_sample:
            config = replace(probe, **options)
            self.pending = self.pool.submit(recognize, raw, config), self.generation, metadata.get('frame_id')
            self.next_sample = now + .8
