"""Validated holography geometry shown over the unmodified CCD detail frame."""
from dataclasses import replace
import json

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui

from .configuration import camera_qimage
from ..holography.geometry import geometry_hardware, project, roi_info, spatial_geometry, validate_profile
from ..holography.target_registration import training_quad


def geometric_identity(hardware):
    value = geometry_hardware(hardware)
    if isinstance(value, dict):
        # Illumination and CCD *display* orientation do not move raw pixels.
        value.pop('dmd_sha256', None)
        value.pop('dmd_input', None)
        settings = value.get('settings', {})
        for name in ('ccdRotationSpinBox', 'ccdHorizontalFlipCheckBox', 'ccdVerticalFlipCheckBox'):
            settings.pop(name, None)
    return value


class CcdGeometryOverlay(QtCore.QObject):
    def __init__(self, detail):
        super().__init__(detail)
        self.detail = detail
        self.window = w = detail.window
        self.config = None
        self.cache_key = None
        self.frame_key = None
        self.pending = self.aligned = False
        w.ccdDetailCalibrationTargetCheckBox.toggled.connect(self.render)
        w.ccdDetailCalibrationFovCheckBox.toggled.connect(self.render)
        w.ccdDetailCalibrationTargetButton.clicked.connect(lambda: detail.run_action(lambda: self.focus(False)))
        w.ccdDetailCalibrationFovButton.clicked.connect(lambda: detail.run_action(lambda: self.focus(True)))
        # Validate hardware changes even while the preview is frozen; no raw
        # images are copied or DMD buffers hashed by this inexpensive check.
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def sync(self, settings):
        if settings.loading or not hasattr(settings.ui,'settings'):
            return
        pending = getattr(settings,'pending',None) or {}
        profile = pending if pending.get('validated') else settings.profile
        c = settings.profile_config()
        self.aligned = bool(settings.aligned and c.mode=='dual' and c.operation=='alignment')
        if self.aligned:
            # SLM2 is the output-side reference. Its map is not a dual-layer model.
            profile = settings.aligned['slm2']
            try:
                c = c.alignment_probe('slm2')
                if c.array_focus_scan and 'focus_distance_mm' in profile:
                    c.slm2_distance_mm = profile['focus_distance_mm']
            except ValueError:
                profile = None
        self.pending = bool(profile and profile != settings.profile)
        self.config = replace(c,geometry_profile=profile) if profile else None
        self.cache_key = None
        self.refresh()

    def frame_changed(self):
        if self.detail.displayed is None:
            return
        raw, metadata, _ = self.detail.displayed
        key = json.dumps([list(raw.shape[:2]),metadata.get('camera'),metadata.get('camera_geometry')],sort_keys=True)
        if key != self.frame_key:
            self.frame_key = key
            self.refresh()

    def refresh(self):
        d, w = self.detail, self.window
        if self.config is None or d.displayed is None:
            self.cache_key = None
            self.frame_key = None
            self.target = self.fov = self.score = self.axes = None
            self.status('未应用全息标定' if self.config is None else '已有标定 · 等待相机画面')
            self.render()
            return
        c = self.config
        raw, metadata, _ = d.displayed
        hardware = geometric_identity(w.holography.hardware_signature(include_illumination=False))
        frame_identity = {k:metadata.get(k) for k in ('camera','camera_geometry')}
        key = json.dumps([hardware,list(raw.shape[:2]),frame_identity],sort_keys=True)
        if key == self.cache_key:
            self.update_thumbnail()
            return
        self.cache_key = key
        self.target = self.fov = self.score = self.axes = None
        try:
            profile = dict(c.geometry_profile)
            profile['hardware'] = geometric_identity(profile.get('hardware'))
            info = validate_profile(profile, c, hardware=hardware, raw_shape=raw.shape)
            camera = hardware.get('camera', {})
            identity = metadata.get('camera') or {}
            expected = camera.get('camera', {})
            for name in ('serial','model'):
                if identity.get(name) and expected.get(name) and identity[name] != expected[name]:
                    raise ValueError('冻结帧来自另一台相机。')
            geometry = spatial_geometry(metadata.get('camera_geometry'))
            if geometry and json.dumps(geometry,sort_keys=True) != json.dumps(camera.get('geometry'),sort_keys=True):
                raise ValueError('当前帧与相机采集几何不一致。')
            self.axes = project(profile['matrix'],[[0,0],[c.target_width_um*.2,0],[0,c.target_height_um*.2]]).tolist()
            self.target = info['quad']
            state = '预览 · 待应用' if self.pending else '已应用'
            if self.aligned:
                state = '对准后 · SLM2'
            mirror = '镜像' if info['mirrored'] else '无镜像'
            note = f"{state} · 原始 CCD 旋转 {info['rotation_deg']:+.1f}° · {mirror}\n红框目标 · 橙框视野"
            try:
                notes = []
                self.score = training_quad(profile,c,notes=notes)
                if self.score is not None:
                    note += ' · 绿框训练 ROI' if c.operation == 'direct' else ' · 绿框评分 ROI'
                    note += '\n'+' · '.join(notes)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                note += '\n训练框不可用，'+str(exc)
            if profile.get('target_plane_assumption'):
                note += '\n棋盘格映射：沿用目标平面 1:1 假设'
            try:
                outer = roi_info(profile['matrix'],replace(c,
                    target_width_um=c.target_width_um*c.observation_fov_scale,
                    target_height_um=c.target_height_um*c.observation_fov_scale),raw.shape)
                self.fov = outer['quad']
                if outer['coverage'] < .99999:
                    note += '\n外围视野部分超出画面，仅显示可见部分'
            except ValueError as exc:
                note += '\n外围视野不可显示：'+str(exc)
            self.status(note)
        except (ValueError, KeyError, TypeError) as exc:
            self.status('标定框已隐藏，请核验并重新应用', str(exc))
        self.render()

    def update_thumbnail(self):
        label = self.window.ccdDetailRectifiedPreview
        if self.target is None or not self.window.ccdDetailCalibrationTargetCheckBox.isChecked():
            label.hide()
            label.clear()
            return
        if not self.window.ccdDetailPage.isVisible():
            return
        raw,metadata,_ = self.detail.displayed
        c = self.config
        scale = min(240/c.target_width_um,136/c.target_height_um)
        w,h = [max(1,round(s*scale)) for s in (c.target_width_um,c.target_height_um)]
        # Project only the thumbnail, without copying or resampling the full capture.
        bounds = np.float32([[0,0],[w,0],[w,h],[0,h]])-.5
        transform = cv2.getPerspectiveTransform(np.float32(self.target),bounds)
        image = cv2.warpPerspective(raw,transform,(w,h))
        label.setPixmap(QtGui.QPixmap.fromImage(camera_qimage(image,metadata=metadata)))
        label.show()

    def status(self, text, reason=None):
        label = self.window.ccdDetailCalibrationStatusLabel
        label.setText(text)
        label.setToolTip(reason or text)

    def render(self, *_):
        w = self.window
        c = self.config
        polygons = []
        for points,check,button,color,style,label in (
            (self.target,w.ccdDetailCalibrationTargetCheckBox,w.ccdDetailCalibrationTargetButton,
             '#ff3030',QtCore.Qt.SolidLine,'标定目标 ROI'),
            (self.fov,w.ccdDetailCalibrationFovCheckBox,w.ccdDetailCalibrationFovButton,
             '#ffb020',QtCore.Qt.DashLine,f'外围视野 ×{c.observation_fov_scale:g}' if c else '外围视野')):
            check.setEnabled(points is not None)
            button.setEnabled(points is not None)
            if points is not None and check.isChecked():
                polygons.append((points,color,style,label))
        if self.score is not None and w.ccdDetailCalibrationTargetCheckBox.isChecked():
            label = '训练 ROI' if c.operation == 'direct' else '评分 ROI'
            polygons.append((self.score,'#00cc88',QtCore.Qt.DashLine,label))
        axes = self.axes if w.ccdDetailCalibrationTargetCheckBox.isChecked() else None
        view = self.detail.view
        if polygons != view.calibration_polygons or axes != view.calibration_axes:
            view.set_calibration_polygons(polygons,axes)
        self.update_thumbnail()

    def focus(self, outer):
        self.refresh()
        polygon = self.fov if outer else self.target
        if polygon is None:
            raise ValueError('没有与当前帧匹配的标定区域，请核验并应用全息标定。')
        check = self.window.ccdDetailCalibrationFovCheckBox if outer else self.window.ccdDetailCalibrationTargetCheckBox
        check.setChecked(True)
        self.detail.view.focus_polygon(polygon)
