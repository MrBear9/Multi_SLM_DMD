"""Validated holography geometry shown over the unmodified CCD detail frame."""
from dataclasses import dataclass, replace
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


def calibration_axes(matrix, config):
    return project(matrix,[[0,0],[config.target_width_um*.2,0],[0,config.target_height_um*.2]]).tolist()


def comparison_identity(hardware, owner):
    # Comparing raw outlines does not require the other panels to be connected.
    if owner == 'dual':
        return hardware
    settings = {k:v for k,v in hardware['settings'].items()
                if k.startswith(('ccd', 'toupcam', owner))}
    return hardware.get('camera'), settings, hardware.get('displays', {}).get(owner)


@dataclass
class Region:
    hardware: dict
    shape: list
    target: list
    center: list
    label: str = '标定目标 ROI'
    fov: list = None
    scale: float = 1.
    score: list = None
    score_label: str = '训练 ROI'
    from_alignment: bool = False

    @classmethod
    def measured(cls, hardware, shape, quad, center, label):
        points = np.asarray(quad,float)
        middle = np.asarray(center,float)
        if (points.shape != (4,2) or middle.shape != (2,) or not np.isfinite(points).all()
                or not np.isfinite(middle).all() or not cv2.isContourConvex(np.float32(points))):
            raise ValueError('标定结果缺少有效的 ROI 边界或中心。')
        return cls(hardware,shape,points.tolist(),middle.tolist(),label)


class CcdGeometryOverlay(QtCore.QObject):
    def __init__(self, detail):
        super().__init__(detail)
        self.detail = detail
        self.window = w = detail.window
        self.config = None
        self.cache_key = None
        self.frame_key = None
        # One read-only measurement per device, independent of the applied matrix.
        self.target = self.fov = self.score = self.axes = None
        self.regions = {}
        self.visible = {}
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
        self.render()

    def sync(self, settings):
        if settings.loading or not hasattr(settings.ui,'settings'):
            return
        try:
            c, profile, self.aligned = settings.preview_mapping()
            if not self.aligned and not (profile and profile.get('validated')):
                profile = settings.profile
            if profile:
                owner = profile.get('signature',profile.get('config',{})).get('mode')
                previous = self.regions.get(owner)
                # Revisiting the dual tab must not undo a newer single-panel measurement.
                if owner != c.mode or (previous and not previous.from_alignment
                        and profile is settings.aligned.get(owner) and profile is not settings.profile):
                    profile = None
            self.pending = bool(profile and profile != settings.profile)
            self.config = replace(c,geometry_profile=profile) if profile else None
        except (ValueError,KeyError):
            self.aligned = self.pending = False
            self.config = None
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

    def remember_dmd(self, quad, center, shape, hardware, label='基准 ROI'):
        if quad is not None:
            self.regions['dmd'] = Region.measured(geometric_identity(hardware),shape,quad,center,label)
            self.cache_key = None
            self.refresh()

    def alignment_applied(self, report, config):
        """Only compare compensated outlines once the proposed offsets are in use."""
        hardware = geometric_identity(report['hardware'])
        for key,row in report['layers'].items():
            for axis,value in zip('XY',row['proposed_panel_px']):
                hardware['settings'][key+'Offset'+axis+'SpinBox'] = value
        measured_regions = {}
        for key,row in report['layers'].items():
            profile = row.get('geometry')
            if profile:
                measured = profile['signature']
                distance = key+'_distance_mm'
                layer = replace(config,mode=key,geometry_profile=profile,geometry_tolerance=config.align_tolerance_px,
                                target_width_um=measured['target_width_um'],
                                target_height_um=measured['target_height_um'],
                                **{distance:measured[distance]})
                try:
                    region,_,_ = self.profile_region(layer,hardware)
                except (ValueError,KeyError,TypeError):
                    continue
                measured_regions[key] = region
            elif row.get('verified_quad_ccd_px'):
                measured_regions[key] = Region.measured(hardware,report['raw_shape'],row['verified_quad_ccd_px'],
                                                        row['verified_center_ccd_px'],'复拍 ROI')
        if report.get('reference_quad_ccd_px'):
            measured_regions['dmd'] = Region.measured(hardware,report['raw_shape'],report['reference_quad_ccd_px'],
                                                      report['reference_ccd_px'],'基准 ROI')
        # A still-open dialog may hold an earlier profile at identical offsets.
        # A subsequent explicit profile preview will restore its own axes and thumbnail.
        if self.config and self.config.mode in measured_regions:
            self.config = None
            self.pending = self.aligned = False
        self.regions.update(measured_regions)
        self.cache_key = None
        self.refresh()

    @staticmethod
    def profile_region(c, hardware):
        profile = dict(c.geometry_profile)
        profile['hardware'] = geometric_identity(profile.get('hardware'))
        info = validate_profile(profile,c,hardware=hardware)
        axes = calibration_axes(profile['matrix'],c)
        region = Region(hardware,profile['raw_shape'],info['quad'],axes[0],scale=c.observation_fov_scale,
                        from_alignment=bool(profile.get('alignment_layer')))
        mirror = '镜像' if info['mirrored'] else '无镜像'
        note = f"原始 CCD 旋转 {info['rotation_deg']:+.1f}° · {mirror}"
        try:
            notes = []
            region.score = training_quad(profile,c,notes=notes)
            if c.operation != 'direct':
                region.score_label = '评分 ROI'
            if notes:
                note += '\n'+' · '.join(notes)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            note += '\n训练框不可用，'+str(exc)
        if profile.get('target_plane_assumption'):
            note += '\n棋盘格映射：沿用目标平面 1:1 假设'
        try:
            outer = roi_info(profile['matrix'],replace(c,
                target_width_um=c.target_width_um*region.scale,
                target_height_um=c.target_height_um*region.scale),region.shape)
            region.fov = outer['quad']
            if outer['coverage'] < .99999:
                note += '\n外围视野部分超出画面，仅显示可见部分'
        except ValueError as exc:
            note += '\n外围视野不可显示：'+str(exc)
        return region,axes,note

    def refresh(self):
        d, w = self.detail, self.window
        c = self.config
        if c is None and not self.regions:
            self.status('未应用全息标定')
            return
        hardware = geometric_identity(w.holography.hardware_signature(include_illumination=False))
        shape, metadata = None, {}
        if d.displayed is not None:
            raw, metadata, _ = d.displayed
            shape = list(raw.shape[:2])
        key = json.dumps([hardware,shape,metadata.get('camera'),metadata.get('camera_geometry')],sort_keys=True)
        if key == self.cache_key:
            self.update_thumbnail()
            return
        self.cache_key = key
        self.target = self.fov = self.score = self.axes = None
        self.visible = {}
        active = None
        reason = None
        if c is not None:
            try:
                active,axes,note = self.profile_region(c,hardware)
                self.regions[c.mode] = active
            except (ValueError,KeyError,TypeError) as exc:
                reason = str(exc)
        if shape is None:
            self.frame_key = None
            self.status('已有标定 · 等待相机画面')
            self.render()
            return
        camera = hardware.get('camera', {})
        identity = metadata.get('camera') or {}
        expected = camera.get('camera', {})
        geometry = spatial_geometry(metadata.get('camera_geometry'))
        if any(identity.get(k) and expected.get(k) and identity[k] != expected[k] for k in ('serial','model')):
            reason = '冻结帧来自另一台相机。'
        elif geometry and json.dumps(geometry,sort_keys=True) != json.dumps(camera.get('geometry'),sort_keys=True):
            reason = '当前帧与相机采集几何不一致。'
        else:
            for owner,region in self.regions.items():
                if region.shape == shape and comparison_identity(region.hardware,owner) == comparison_identity(hardware,owner):
                    self.visible[owner] = region
        lines = []
        if active and c.mode in self.visible:
            self.target,self.fov,self.score,self.axes = active.target,active.fov,active.score,axes
            state = '对准后' if self.aligned else '预览 · 待应用' if self.pending else '已应用'
            lines.append(f'{c.mode.upper()} · {state}\n{note}')
        elif self.visible:
            lines.append('实测参考 · '+' / '.join(k.upper() for k in self.visible))
        else:
            lines.append('标定框已隐藏，请核验并重新应用')
        if len(self.visible)>1:
            ref = next(k for k in ('dmd','slm1','slm2') if k in self.visible)
            lines.append(f'相对 {ref.upper()} 中心 ΔX / ΔY（原始 px）')
            for key,item in self.visible.items():
                if key != ref:
                    dx,dy = np.subtract(item.center,self.visible[ref].center)
                    lines.append(f'{key.upper()}  {dx:+.2f} / {dy:+.2f}')
        self.status('\n'.join(lines),reason)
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
        targets = w.ccdDetailCalibrationTargetCheckBox
        fovs = w.ccdDetailCalibrationFovCheckBox
        for check,button,available in (
                (targets,w.ccdDetailCalibrationTargetButton,bool(self.visible)),
                (fovs,w.ccdDetailCalibrationFovButton,any(r.fov for r in self.visible.values()))):
            check.setEnabled(available)
            button.setEnabled(available)
        polygons = []
        for key,color,style in (('slm1','#ff6262',QtCore.Qt.SolidLine),
                                ('slm2','#39d4ff',QtCore.Qt.DashLine),
                                ('dmd','#ffe565',QtCore.Qt.DotLine),
                                ('dual','#d8a1ff',QtCore.Qt.DashDotLine)):
            r = self.visible.get(key)
            if r is None:
                continue
            suffix = ' · '+('SLM1+SLM2' if key=='dual' else key.upper())
            auxiliary = QtCore.Qt.DashDotLine if key == 'slm2' else QtCore.Qt.DashLine
            if targets.isChecked():
                polygons.append((r.target,color,style,r.label+suffix))
                if r.score is not None:
                    polygons.append((r.score,'#00dd99',auxiliary,r.score_label+suffix))
            if fovs.isChecked() and r.fov is not None:
                polygons.append((r.fov,'#ffb020',auxiliary,f'外围视野 ×{r.scale:g}'+suffix))
        axes = self.axes if targets.isChecked() else None
        view = self.detail.view
        if polygons != view.calibration_polygons or axes != view.calibration_axes:
            view.set_calibration_polygons(polygons,axes)
        self.update_thumbnail()

    def focus(self, outer):
        self.refresh()
        polygon = [p for r in self.visible.values() for p in ((r.fov if outer else r.target) or [])]
        if not polygon:
            raise ValueError('没有与当前帧匹配的标定区域，请核验并应用全息标定。')
        check = self.window.ccdDetailCalibrationFovCheckBox if outer else self.window.ccdDetailCalibrationTargetCheckBox
        check.setChecked(True)
        self.detail.view.focus_polygon(polygon)
