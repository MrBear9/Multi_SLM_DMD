"""PNG exports of fresh, frozen and DMD measurement frames."""
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
import time

from PyQt5 import QtCore, QtWidgets

from .camera_worker import CaptureRequest, save_capture
from .array_preview import recognize
from .ccd_geometry_overlay import geometric_identity, matching_regions
from .configuration import input_path, read_values
from ..holography.acquisition import white_level
from ..utils.image_transforms import ImageTransform


def frame_measurements(offsets, regions, hardware, probe, raw, metadata):
    """Runs off the GUI thread. Coordinates always precede CCD display transforms."""
    data = {}
    if offsets:
        data['panel_offsets_px'] = offsets
    if regions:
        matched, _ = matching_regions(regions, hardware, list(raw.shape[:2]), metadata)
        if matched:
            data['reference_regions'] = {key: region.record() for key,region in matched.items()}
    if probe:
        owner, config = probe
        # Live preview detections are asynchronous and may belong to an older frame.
        try:
            white = white_level(config.camera_white, metadata, raw)
            result = dict(owner=owner)
            recognize(raw, replace(config,camera_white=white), result)
            data['spot_array'] = result
        except Exception as exc:
            data['spot_array_warning'] = str(exc)
    return data


class FrozenFrameWriter(QtCore.QThread):
    def __init__(self, request, packet, parent):
        super().__init__(parent)
        self.request, self.packet = request, packet
        self.error = None

    def run(self):
        try:
            raw, metadata = self.packet
            transform = ImageTransform(**metadata.get('image_transform', {}))
            image = raw if transform.is_identity else transform.apply_array(raw)
            save_capture(self.request, image, metadata, raw)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.packet = None


class CaptureExport(QtCore.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.dialog_open = False
        self.job = None
        self.held = None
        window.ccdSaveAsButton.clicked.connect(lambda: self.save_as(detail=False))
        window.ccdDetailSaveAsButton.clicked.connect(lambda: self.save_as(detail=True))

    def snapshot(self, imaging=None):
        w = self.window
        settings = imaging.settings if imaging else w.settings or read_values(w)
        if not settings['saveManifestCheckBox']:
            return
        offsets = {}
        for key in w.devices:
            values = settings
            if not imaging and key in w.inputs.tests:
                values = w.inputs.test_values(key,settings,w.inputs.tests[key][0])
            offsets[key] = [values[key+'Offset'+axis+'SpinBox'] for axis in 'XY']
        overlay = w.ccd_detail.geometry_overlay
        regions = {key:r for key,r in overlay.regions.items() if key not in overlay.unconfirmed}
        if imaging:
            # The held frame has its own DMD measurement, even when matching failed.
            regions.pop('dmd', None)
        hardware = geometric_identity(w.holography.hardware_signature(include_illumination=False)) if regions else None
        active = w.inputs.preview.active_probe(w)
        probe = None
        if active:
            owner, _, config, options = active
            probe = (owner, replace(config, **options))
        return partial(frame_measurements, offsets, regions, hardware, probe)

    def hold_imaging(self, task):
        from ..holography.dmd_imaging import focal_length, reference_span
        raw, frame = task.packet
        c = task.config
        f, warning = task.result
        result = dict(assisted=True, array_count=c.array_count, focus_samples=task.samples,
                      pattern_size_px=[c.align_dmd_width,c.align_dmd_height],
                      roi_size_px=[c.reference_width,c.reference_height])
        result['probe_span_px'] = reference_span(*result['pattern_size_px'])
        result['extrapolated'] = any(a>b for a,b in zip(result['roi_size_px'],result['probe_span_px']))
        result.update(nominal_focal_length_mm=focal_length(c), best_focal_length_mm=f,
                      lens_size_px=[c.slm2_width,c.slm2_height],
                      inter_slm_mm=c.inter_slm_mm, slm2_distance_mm=c.slm2_distance_mm)
        if warning:
            result['warning'] = warning
        if task.reference:
            quad, center, _ = task.reference
            result.update(quad_ccd_px=quad, center_ccd_px=center, centers_ccd_px=task.centers,
                          matched_ids=task.matched_ids,dmd_px_to_ccd=task.mapping)
        self.held = (raw, dict(frame, save_source='dmd_imaging', dmd_imaging=result)), self.snapshot(task)
        self.update_actions()

    def available(self):
        w = self.window
        return not (self.dialog_open or self.job is not None or (w.automation_active and not self.held)
                    or w.device_task is not None or w.disconnecting or w.closing)

    def update_actions(self):
        w = self.window
        available = self.available()
        live = w.camera_ready and w.received_frames > 0
        frozen = w.ccd_detail.frozen and w.ccd_detail.displayed is not None
        w.ccdSaveAsButton.setEnabled(available and live)
        w.ccdDetailSaveAsButton.setEnabled(available and (live or frozen or self.held is not None))
        w.ccdDetailCaptureButton.setEnabled(available if self.held else w.ccdCaptureButton.isEnabled())
        w.ccdDetailCaptureButton.setText('保存测量帧' if self.held else '保存')

    def write_packet(self, path, overwrite, values, pinned):
        packet, measurements = pinned
        request = CaptureRequest(path, 0, overwrite, values['saveManifestCheckBox'],
            {'experiment': values['sessionNameEdit'], 'demo': self.window.demo, 'automatic': False},
            float('inf'), measurements=measurements)
        self.job = FrozenFrameWriter(request, packet, self)
        self.job.finished.connect(self.finished)
        self.job.start()
        self.update_actions()
        self.window.statusBar().showMessage('正在保存图像：' + str(path))

    def save_as(self, detail=False):
        w = self.window
        if not self.available():
            return
        # Keep the frame and its orientation before opening the nested dialog loop.
        # Published raw arrays are owned by their packets and are never reused.
        pinned = self.held
        if not pinned and detail and w.ccd_detail.frozen and w.ccd_detail.displayed is not None:
            raw, metadata, _ = w.ccd_detail.displayed
            pinned = (raw, dict(deepcopy(metadata), save_source='frozen_preview')), w.ccd_detail.frozen_measurements
        worker = w.camera
        if not pinned and not (w.camera_ready and worker is not None):
            return
        values = dict(w.settings) if w.settings is not None else read_values(w)
        self.dialog_open = True
        self.update_actions()
        try:
            title = 'DMD 测量帧另存为' if self.held else '冻结帧另存为' if pinned else '新采集帧另存为'
            name = 'frame_' + time.strftime('%Y%m%d_%H%M%S') + '.png'
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                w, title, str(input_path(values['outputDirectoryEdit']) / name),
                'PNG 图像 (*.png)', options=QtWidgets.QFileDialog.DontConfirmOverwrite)
            if not chosen or w.closing:
                return
            path = Path(chosen)
            if not path.suffix:
                path = path.with_suffix('.png')
            if path.suffix.lower() != '.png':
                raise ValueError('请使用 .png 文件名，以保留采集图像的位深。')
            path = path.resolve()
            if path.is_dir():
                raise ValueError('请选择文件名，不能保存到同名目录。')
            overwrite = path.exists()
            if overwrite and QtWidgets.QMessageBox.question(
                    w, '确认覆盖', f'文件已存在，是否覆盖？\n{path}',
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                return
            if w.closing:
                return
            if not pinned:
                if w.camera is not worker or not w.camera_ready or w.disconnecting:
                    raise ValueError('相机连接已改变，请连接就绪后重新另存。')
                # The freshness barrier is created after the save dialog closes.
                w.queue_capture(path.name, destination=path, overwrite=overwrite)
                w.statusBar().showMessage('正在采集新帧并另存：' + str(path))
            else:
                self.write_packet(path, overwrite, values, pinned)
        except Exception as exc:
            # Export failures must not stop an experiment or camera recording.
            QtWidgets.QMessageBox.warning(w, '另存失败', str(exc))
        finally:
            self.dialog_open = False
            self.update_actions()

    def finished(self):
        w = self.window
        job, self.job = self.job, None
        if job.error:
            w.statusBar().showMessage('图像保存失败：' + job.error)
            if not w.closing:
                QtWidgets.QMessageBox.warning(w, '另存失败', job.error)
        else:
            w.on_capture(str(job.request.path))
        job.deleteLater()
        self.update_actions()
        if w.closing:
            w.close()
