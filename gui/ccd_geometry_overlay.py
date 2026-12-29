"""Validated holography geometry shown over the unmodified CCD detail frame."""
from dataclasses import dataclass, replace
import json

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .configuration import camera_qimage, read_values
from .ccd_roi_panel import HARDWARE_ROIS, HardwareRoiList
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
    point_sets: list = None
    uses_slm2_lens: bool = False
    pattern_size: list = None
    probe_span_px: list = None
    image_size: list = None
    probe_span: list = None
    target_size: list = None
    matrix: list = None
    axes: list = None
    note: str = ''
    preliminary: bool = False
    profile: dict = None
    limit_hint: str = ''
    centered: bool = False

    def show_alignment_limit(self, guidance, applied):
        axes = '/'.join(axis for axis,limited in zip('XY',guidance['limited_axes']) if limited)
        dx,dy = guidance['remaining_ccd_px']
        self.limit_hint = axes+' 超限'
        stage = '已应用限内补偿' if applied else '限内补偿待应用'
        self.note += (f'\n{stage} · 面板 {axes} 受限。复拍中心相对 DMD ({dx:+.2f}, {dy:+.2f}) px。'
                      f'\n后续粗调本片，使光斑在原始 CCD 上移动 ({-dx:+.2f}, {-dy:+.2f}) px。')

    def describe_axes(self):
        origin,x,y = np.asarray(self.axes)
        u,v = x-origin,y-origin
        angle = np.degrees(np.arctan2(u[1],u[0]))
        mirror = '镜像' if u[0]*v[1]<u[1]*v[0] else '无镜像'
        return f'+X 在原始 CCD 中的方向 {angle:+.1f}° · {mirror}'

    @property
    def estimated(self):
        span = self.probe_span_px or self.pattern_size or self.probe_span
        size = self.image_size or self.target_size
        return bool(span and size and any(a>b for a,b in zip(size,span)))

    @classmethod
    def measured(cls, hardware, shape, quad, center, label, centers=None):
        points = np.asarray(quad,float)
        middle = np.asarray(center,float)
        if (points.shape != (4,2) or middle.shape != (2,) or not np.isfinite(points).all()
                or not np.isfinite(middle).all() or not cv2.isContourConvex(np.float32(points))):
            raise ValueError('标定结果缺少有效的 ROI 边界或中心。')
        return cls(hardware,shape,points.tolist(),middle.tolist(),label,
                   point_sets=[centers] if centers else None)

    def record(self):
        data = dict(label=self.label, quad_ccd_px=self.target, center_ccd_px=self.center)
        if self.centered:
            data['measurement_offset_px'] = [0,0]
        if self.score is not None:
            data.update(score_quad_ccd_px=self.score, score_label=self.score_label)
        if self.fov is not None:
            data['fov_quad_ccd_px'] = self.fov
        if self.point_sets:
            data['point_sets_ccd_px'] = self.point_sets
        if self.axes:
            data['axes_ccd_px'] = self.axes
        if self.pattern_size:
            data.update(pattern_size_px=self.pattern_size,roi_size_px=self.image_size)
        if self.probe_span_px:
            data['probe_span_px'] = self.probe_span_px
        if self.target_size:
            data['target_size_um'] = self.target_size
        if self.probe_span:
            data['probe_span_um'] = self.probe_span
        if self.estimated:
            data['extrapolated'] = True
        return data


def matching_regions(regions, hardware, shape, metadata, *, historical=False):
    """Use the same raw-frame and device checks for overlays and exported references."""
    camera = hardware.get('camera', {})
    identity = metadata.get('camera') or {}
    expected = camera.get('camera', {})
    geometry = spatial_geometry(metadata.get('camera_geometry'))
    if any(identity.get(k) and expected.get(k) and identity[k] != expected[k] for k in ('serial','model')):
        return {}, '冻结帧来自另一台相机。'
    if geometry and json.dumps(geometry,sort_keys=True) != json.dumps(camera.get('geometry'),sort_keys=True):
        return {}, '当前帧与相机采集几何不一致。'
    matched = {}
    for owner, region in regions.items():
        if region.uses_slm2_lens and region.hardware.get('displays',{}).get('slm2') != hardware.get('displays',{}).get('slm2'):
            continue
        old = comparison_identity(region.hardware,owner)
        current = comparison_identity(hardware,owner)
        if historical:
            old = comparison_identity(region.hardware,'ccd'),region.hardware.get('displays',{}).get(owner)
            current = comparison_identity(hardware,'ccd'),hardware.get('displays',{}).get(owner)
        if region.shape == shape and old == current:
            matched[owner] = region
    return matched, None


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
        self.deleted_profiles = {}
        self.visible = {}
        # Rough outlines from a focus lock. Preview only: never exported, never
        # applied, and replaced once the hardware has a validated calibration.
        self.preliminary = {}
        self.visible_preliminary = {}
        self.history = {}
        self.predictions = {}
        self.coarse_tolerance = None
        self.remeasured_guidance = {}
        self.visible_comparisons = []
        self.unconfirmed = set()
        self.pending = self.aligned = False
        self.selected = None
        self.roi_list = HardwareRoiList(w.ccdDetailRoiGroupBox)
        w.ccdDetailRoiLayout.insertWidget(0, self.roi_list)
        self.coarse_button = QtWidgets.QPushButton('按已有 ROI 粗对准')
        self.coarse_button.setToolTip('需要与当前画面匹配的 DMD、SLM1 和 SLM2 方向与中心')
        self.coarse_button.clicked.connect(lambda: detail.run_action(self.coarse_alignment))
        w.ccdDetailRoiLayout.insertWidget(1,self.coarse_button)
        self.coarse_summary = QtWidgets.QLabel()
        self.coarse_summary.setWordWrap(True)
        self.coarse_summary.hide()
        w.ccdDetailRoiLayout.insertWidget(2,self.coarse_summary)
        self.compare_controls = QtWidgets.QWidget()
        bar = QtWidgets.QHBoxLayout(self.compare_controls)
        bar.setContentsMargins(0,0,0,0)
        self.compare_checks = []
        for label in ('上次实测框','补偿预测框'):
            check = QtWidgets.QCheckBox(label)
            check.setChecked(True)
            bar.addWidget(check)
            self.compare_checks.append(check)
            check.toggled.connect(self.render)
        w.ccdDetailRoiLayout.insertWidget(3,self.compare_controls)
        self.roi_list.selectionChanged.connect(self.selection_changed)
        for row in self.roi_list.rows.values():
            row.removeRequested.connect(self.remove_region)
            row.target.toggled.connect(self.render)
            row.fov.toggled.connect(self.render)
        w.ccdDetailCalibrationTargetButton.clicked.connect(lambda: detail.run_action(lambda: self.focus(False)))
        w.ccdDetailCalibrationFovButton.clicked.connect(lambda: detail.run_action(lambda: self.focus(True)))
        # Validate hardware changes even while the preview is frozen; no raw
        # images are copied or DMD buffers hashed by this inexpensive check.
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.render()

    def remove_region(self, key):
        self.history.pop(key,None)
        self.predictions.pop(key,None)
        self.unconfirmed.discard(key)
        removed = self.regions.pop(key,None)
        if removed and removed.profile:
            self.deleted_profiles[key] = removed.profile
        self.preliminary.pop(key,None)
        if self.config is not None and self.config.mode == key:
            self.deleted_profiles[key] = self.config.geometry_profile
            self.config = None
            self.pending = self.aligned = False
        self.cache_key = None
        self.refresh()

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
                if profile == self.deleted_profiles.get(owner) or owner != c.mode or (previous and not previous.from_alignment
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

    def remember_dmd(self, quad, center, shape, hardware, label='基准 ROI', centers=None, assisted=False,
                     pattern_size=None, image_size=None, matrix=None,centered=False):
        if quad is not None:
            region = Region.measured(geometric_identity(hardware),shape,quad,center,label,centers)
            region.uses_slm2_lens = assisted
            region.centered = centered
            self.unconfirmed.discard('dmd')
            region.pattern_size,region.image_size = pattern_size,image_size
            if matrix is not None:
                from ..holography.dmd_imaging import reference_span
                region.probe_span_px = reference_span(*pattern_size)
                region.matrix = matrix
                region.axes = project(matrix,[[0,0],[.2*image_size[0],0],[0,.2*image_size[1]]]).tolist()
                region.note = f'{label} · 中心 ({center[0]:.2f}, {center[1]:.2f}) px\n'+region.describe_axes()
            if centered:
                region.note += '\n机械粗调：面板中心复测（偏移 0, 0）'
            self.regions['dmd'] = region
            self.preliminary.pop('dmd', None)
            self.cache_key = None
            self.refresh()

    def mark_unconfirmed(self,key):
        self.unconfirmed.add(key)
        self.cache_key = None
        self.refresh()

    def remember_focus(self, report, hardware, *, centered=False):
        """Keep the focus-lock estimate for one SLM until a real calibration replaces it."""
        estimate = report.get('roi_estimate')
        if not estimate:
            return
        key = estimate.get('layer')
        if key not in ('slm1', 'slm2'):
            return
        identity = geometric_identity(hardware)
        shape = estimate.get('raw_shape')
        previous = self.regions.get(key)
        if not shape:
            return
        try:
            region = Region.measured(identity,shape,estimate['quad_ccd_px'],
                                     estimate['center_ccd_px'],'聚焦估算 ROI')
        except (ValueError,KeyError,TypeError):
            return
        region.preliminary = True
        region.centered = centered
        region.target_size = estimate.get('target_size_um')
        region.probe_span = estimate.get('probe_span_um')
        region.scale = estimate.get('fov_scale', 1.)
        region.fov = estimate.get('fov_ccd_px')
        region.axes = estimate.get('axes_ccd_px')
        region.matrix = estimate.get('matrix')
        direction = '非对称点阵推定方向' if region.axes else '方向未确认'
        quality = f" · RMS {estimate['rms_px']:.2f} px" if 'rms_px' in estimate else ''
        region.note = (f'聚焦估算 · 未验证\n{estimate.get("matched", "?")} 点单帧拟合，'
                       f'聚焦 {report.get("selected_mm", 0):g} mm\n'
                       f'{direction}{quality}，仅供预览')
        if region.estimated:
            region.note += '\n探针跨度小于目标，轮廓为外推估算'
        if centered:
            region.note += '\n机械粗调：面板中心复测（偏移 0, 0）'
        self.unconfirmed.discard(key)
        if previous:
            self.history[key] = previous
            self.regions.pop(key,None)
            if previous.profile:
                self.deleted_profiles[key] = previous.profile
            if self.config and self.config.mode == key:
                self.config = None
                self.pending = self.aligned = False
        self.preliminary[key] = region
        self.cache_key = None
        self.refresh()

    def input_changed(self, config):
        """Resize comparison outlines only. A changed input never revalidates a calibration."""
        from ..holography.alignment import dmd_reference_quad
        for key,r in [*self.regions.items(), *self.preliminary.items()]:
            store = self.preliminary if r.preliminary else self.regions
            if key == 'dmd' and r.pattern_size and r.point_sets:
                size = [config.reference_width,config.reference_height]
                if size == r.image_size:
                    continue
                if r.matrix is not None:
                    quad = project(r.matrix,np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])*size).tolist()
                    r.axes = project(r.matrix,[[0,0],[.2*size[0],0],[0,.2*size[1]]]).tolist()
                else:
                    grid = np.asarray(r.point_sets[0],float).reshape(9,9,2)
                    quad = dmd_reference_quad(grid,r.pattern_size,size)
                if quad is None:
                    del store[key]
                else:
                    store[key] = replace(r,target=quad,image_size=size)
            elif r.matrix is not None:
                c = replace(config,mode=key).resolve_target_size()
                size = [c.target_width_um,c.target_height_um]
                if size == r.target_size:
                    continue
                try:
                    quad = roi_info(r.matrix,c,r.shape)['quad']
                except ValueError:
                    del store[key]
                    continue
                outer = replace(c,target_width_um=size[0]*r.scale,target_height_um=size[1]*r.scale)
                try:
                    fov = roi_info(r.matrix,outer,r.shape)['quad'] if r.fov else None
                except ValueError:
                    fov = None
                store[key] = replace(r,target=quad,target_size=size,score=None,fov=fov,
                    axes=calibration_axes(r.matrix,c) if r.axes else None,
                    label=r.label if r.preliminary else '映射 ROI',probe_span=r.probe_span or r.target_size)
        self.cache_key = None
        self.refresh()

    def remember_coordinates(self, report):
        """Show the measured original poses after the task restores the displays."""
        hardware = geometric_identity(report['hardware'])
        for key,row in report['layers'].items():
            if key not in ('slm1','slm2'):
                continue
            region = Region.measured(hardware,report['raw_shape'],row['quad_ccd_px'],row['center_ccd_px'],'补偿前 ROI',
                                     row.get('centers_ccd_px'))
            region.matrix = row['matrix']
            region.target_size,region.probe_span = row['target_size_um'],row['probe_span_um']
            w,h = region.target_size
            region.axes = project(region.matrix,[[0,0],[.2*w,0],[0,.2*h]]).tolist()
            region.scale = report.get('fov_scale',1.)
            if region.scale>1:
                corners = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])*[w,h]*region.scale
                try:
                    outer = project(region.matrix,corners)
                    if cv2.isContourConvex(np.float32(outer)):
                        region.fov = outer.tolist()
                except ValueError:
                    pass
            region.note = '补偿前实测 · 原始 CCD 中心 (%.2f, %.2f) px'%tuple(region.center)
            if row.get('error_ccd_px') is not None:
                region.note += ' · 相对 DMD (%+.2f, %+.2f) px'%tuple(row['error_ccd_px'])
            region.note += '\n'+region.describe_axes()
            self.regions[key] = region
            self.unconfirmed.discard(key)
            self.preliminary.pop(key,None)
            if self.config and self.config.mode == key:
                self.config = None
                self.pending = self.aligned = False
        if report.get('reference_quad_ccd_px'):
            self.remember_dmd(report['reference_quad_ccd_px'],report['reference_ccd_px'],report['raw_shape'],
                              report['hardware'],centers=report['reference_centers_ccd_px'],
                              pattern_size=report['reference_pattern_size_px'],image_size=report['reference_size_px'],
                              matrix=report['reference_matrix'],assisted=True)
        else:
            self.cache_key = None
            self.refresh()

    def show_pending_limits(self, report):
        for key,row in report['layers'].items():
            region = self.regions.get(key)
            if region and row.get('aligned') is False and any(row.get('limited_axes',[])):
                region.show_alignment_limit(row,False)
        self.cache_key = None
        self.refresh()

    def alignment_applied(self, report, config):
        """Only compare compensated outlines once the proposed offsets are in use."""
        hardware = geometric_identity(report['hardware'])
        for axis,delta in zip('XY',report.get('dmd_delta_panel_px',[])):
            field = 'dmdOffset'+axis+'SpinBox'
            hardware['settings'][field] = hardware['settings'].get(field,0)+delta
        for key,row in report['layers'].items():
            hardware['settings'].update(row.get('orientation',{}))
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
                                                        row['verified_center_ccd_px'],'复拍 ROI',row.get('verified_centers_ccd_px'))
                measured_regions[key].target_size = row.get('target_size_um')
                measured_regions[key].probe_span = report.get('probe_size_um')
        if report.get('reference_quad_ccd_px'):
            measured_regions['dmd'] = Region.measured(hardware,report['raw_shape'],report['reference_quad_ccd_px'],
                                                      report['reference_ccd_px'],'基准 ROI',report.get('reference_centers_ccd_px'))
            measured_regions['dmd'].pattern_size = report.get('reference_pattern_size_px')
            region = measured_regions['dmd']
            region.image_size = report.get('reference_size_px')
            region.matrix = report.get('reference_matrix')
            if region.matrix is not None:
                from ..holography.dmd_imaging import reference_span
                region.probe_span_px = reference_span(*region.pattern_size)
                w,h = region.image_size
                region.axes = project(region.matrix,[[0,0],[.2*w,0],[0,.2*h]]).tolist()
                region.note = f'基准 ROI · 中心 ({region.center[0]:.2f}, {region.center[1]:.2f}) px\n'+region.describe_axes()
        # A still-open dialog may hold an earlier profile at identical offsets.
        # A subsequent explicit profile preview will restore its own axes and thumbnail.
        if self.config and self.config.mode in measured_regions:
            self.config = None
            self.pending = self.aligned = False
        self.regions.update(measured_regions)
        self.unconfirmed.difference_update(measured_regions)
        for key in measured_regions:
            self.deleted_profiles.pop(key,None)
            self.preliminary.pop(key, None)
        self.cache_key = None
        self.refresh()

    @staticmethod
    def profile_region(c, hardware):
        profile = dict(c.geometry_profile)
        profile['hardware'] = geometric_identity(profile.get('hardware'))
        info = validate_profile(profile,c,hardware=hardware)
        axes = calibration_axes(profile['matrix'],c)
        region = Region(hardware,profile['raw_shape'],info['quad'],axes[0],scale=c.observation_fov_scale,
                        from_alignment=bool(profile.get('alignment_layer')),profile=c.geometry_profile)
        if profile.get('method') == 'dot_array':
            region.matrix = profile['matrix']
            region.point_sets = profile.get('camera_px')
            region.probe_span = profile.get('probe_span_um')
            region.target_size = [c.target_width_um,c.target_height_um]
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
        region.axes = axes
        region.note = note
        if profile.get('alignment_guidance'):
            region.show_alignment_limit(profile['alignment_guidance'],True)
        return region,axes,note

    def exposure_region(self):
        packet = self.detail.latest
        if packet is None or not (self.regions or self.preliminary or self.predictions):
            return None
        raw,metadata,_ = packet
        hardware = geometric_identity(self.window.holography.hardware_signature(include_illumination=False))
        shape = list(raw.shape[:2])
        for key in ('dmd',self.selected,'slm1','slm2'):
            if key in self.unconfirmed:
                continue
            for store in (self.regions,self.preliminary,self.predictions):
                region = store.get(key)
                if region and not region.centered and matching_regions({key:region},hardware,shape,metadata)[0]:
                    return shape,region.target
        return None

    def display_region(self,key):
        return (self.visible.get(key) or self.visible_preliminary.get(key) or
                next((items[key] for items in reversed(self.visible_comparisons) if key in items),None))

    def selected_region(self):
        return self.display_region(self.selected)

    def shows(self, key, option):
        row = self.roi_list.rows.get(key)
        return True if row is None else getattr(row, option).isChecked()

    def selection_changed(self, key):
        if self.display_region(key) is None:
            return
        self.selected = key
        self.update_status_text()
        self.render()

    def update_status_text(self, reason=None):
        c = self.config
        lines = []
        active = self.visible.get(c.mode) if c is not None else None
        selected = self.selected_region()
        if selected is not None and (active is None or self.selected != c.mode):
            detail = selected.note or (
                f'{selected.label} · 中心 ({selected.center[0]:.1f}, {selected.center[1]:.1f}) px')
            if self.selected not in self.visible and self.selected not in self.visible_preliminary:
                source = '补偿预测框' if self.visible_comparisons[-1].get(self.selected) is selected else '上次测量框'
                detail = f'{source} · 中心 ({selected.center[0]:.2f}, {selected.center[1]:.2f}) px'
            lines.append(f'{self.selected.upper()} · {detail}')
        if active is not None:
            state = '对准后' if self.aligned else '预览 · 待应用' if self.pending else '已应用'
            lines.append(f'{c.mode.upper()} · {state}\n{active.note or active.label}')
        elif selected is not None:
            pass
        elif self.visible:
            lines.append('实测参考 · '+' / '.join(k.upper() for k in self.visible))
        elif self.visible_preliminary:
            lines.append('聚焦估算 · 未验证 · '+' / '.join(k.upper() for k in self.visible_preliminary))
        else:
            lines.append('标定框已隐藏，请核验并重新应用')
        regions = {**self.visible_preliminary, **self.visible}
        if len(regions)>1:
            ref = next((k for k in ('dmd','slm1','slm2') if k in regions), next(iter(regions)))
            lines.append(f'相对 {ref.upper()} 中心 ΔX / ΔY（原始 px）')
            for key,item in regions.items():
                if key != ref:
                    dx,dy = np.subtract(item.center,regions[ref].center)
                    lines.append(f'{key.upper()}  {dx:+.2f} / {dy:+.2f}'+('（估算）' if item.preliminary else ''))
        lines.extend(self.remeasured_guidance.values())
        self.status('\n'.join(lines), reason)

    def refresh(self):
        d, w = self.detail, self.window
        c = self.config
        if c is None and not self.regions and not self.preliminary and not self.history and not self.predictions:
            self.remeasured_guidance.clear()
            self.visible_comparisons = []
            self.visible = {}
            self.visible_preliminary = {}
            self.selected = None
            self.roi_list.set_selected(None)
            self.target = self.fov = self.score = self.axes = None
            self.status('未应用全息标定')
            self.render()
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
        self.remeasured_guidance.clear()
        self.visible = {}
        reason = None
        if c is not None:
            try:
                active, axes, note = self.profile_region(c,hardware)
                self.regions[c.mode] = active
                self.preliminary.pop(c.mode, None)
            except (ValueError,KeyError,TypeError) as exc:
                reason = str(exc)
        if shape is None:
            self.visible_comparisons = []
            self.coarse_summary.hide()
            self.frame_key = None
            self.visible = {}
            self.visible_preliminary = {}
            self.selected = None
            self.roi_list.set_selected(None)
            self.target = self.fov = self.score = self.axes = None
            self.status('已有标定 · 等待相机画面')
            self.render()
            return
        self.visible, mismatch = matching_regions(self.regions,hardware,shape,metadata)
        self.visible_comparisons = [
            matching_regions(self.history,hardware,shape,metadata,historical=True)[0],
            matching_regions(self.predictions,hardware,shape,metadata)[0]]
        # Estimates stay stored but only draw when the shown frame matches them;
        # the hold frame may arrive before the live preview adopts its size.
        self.visible_preliminary, _ = matching_regions(self.preliminary,hardware,shape,metadata)
        self.visible_preliminary = {k: r for k, r in self.visible_preliminary.items() if k not in self.visible}
        current = {**self.visible_preliminary,**self.visible}
        reference = current.get('dmd')
        if reference and not reference.centered and 'dmd' not in self.unconfirmed and self.coarse_tolerance:
            for owner in ('slm1','slm2'):
                item = current.get(owner)
                if (item and not item.centered and owner not in self.unconfirmed
                        and owner in self.history and item is not self.history[owner]
                        and owner in self.visible_comparisons[1] and not item.limit_hint):
                    delta = np.subtract(reference.center,item.center)
                    if np.linalg.norm(delta)>self.coarse_tolerance:
                        self.remeasured_guidance[owner] = (f'复测超限，请粗调 {owner.upper()}，使光斑在原始 CCD 上移动 '
                                                          f'({delta[0]:+.2f}, {delta[1]:+.2f}) px。')
        reason = mismatch or reason
        if self.display_region(self.selected) is None:
            self.selected = None
        if self.selected is None and (current or any(self.visible_comparisons)):
            pool = current or next(items for items in reversed(self.visible_comparisons) if items)
            self.selected = (c.mode if c is not None and c.mode in pool else
                             next((k for k in HARDWARE_ROIS if k in pool), next(iter(pool))))
        self.roi_list.set_selected(self.selected)
        self.update_status_text(reason)
        self.render()

    def update_thumbnail(self):
        label = self.window.ccdDetailRectifiedPreview
        selected = self.selected_region()
        if (selected is None or selected.target is None
                or not self.shows(self.selected, 'target')
                or not self.window.ccdDetailPage.isVisible()):
            label.hide()
            label.clear()
            return
        raw,metadata,_ = self.detail.displayed
        if selected.target_size:
            width, height = selected.target_size
        elif selected.image_size:
            width, height = selected.image_size
        elif self.config is not None:
            width, height = self.config.target_width_um, self.config.target_height_um
        else:
            width, height = 1., 1.
        scale = min(240/width,136/height)
        w,h = [max(1,round(s*scale)) for s in (width,height)]
        # Project only the thumbnail, without copying or resampling the full capture.
        bounds = np.float32([[0,0],[w,0],[w,h],[0,h]])-.5
        transform = cv2.getPerspectiveTransform(np.float32(selected.target),bounds)
        if self.detail.dmd_pixels is not None:
            raw,metadata = self.detail.dmd_pixels,{}
        elif not self.detail.focus.raw_button.isHidden():
            metadata = dict(metadata,preview_range=None)
        image = cv2.warpPerspective(raw,transform,(w,h))
        label.setPixmap(QtGui.QPixmap.fromImage(camera_qimage(image,metadata=metadata)))
        label.show()

    def status(self, text, reason=None):
        label = self.window.ccdDetailCalibrationStatusLabel
        label.setText(text)
        label.setToolTip(reason or text)

    def render(self, *_):
        w = self.window
        regions = {**self.visible_preliminary, **self.visible}
        self.coarse_button.setEnabled(all(k not in self.unconfirmed and k in regions and regions[k].axes and regions[k].matrix is not None
                                          for k in HARDWARE_ROIS))
        self.compare_controls.setVisible(any(self.visible_comparisons))
        selected = self.selected_region()
        for key, row in self.roi_list.rows.items():
            region = self.display_region(key)
            row.set_available(bool(region and region.target), bool(region and region.fov))
            hint = ('待复核' if key in self.unconfirmed else region.limit_hint) if region else ''
            if key in self.remeasured_guidance:
                hint = '复测偏差超限'
            row.limit.setText(hint)
            row.limit.setVisible(bool(hint))
            row.limit.setToolTip(self.remeasured_guidance.get(key) or (region.note if region and region.limit_hint else ''))
            row.remove_action.setEnabled(any(key in store for store in (self.regions,self.preliminary,self.history,self.predictions)))
            if region is not None and region.preliminary:
                row.set_tooltip('聚焦估算 ROI · 未验证 · 仅供预览，正式结果以几何标定为准')
            else:
                row.set_tooltip(None if region is not None else (
                    '已有该硬件标定，但与当前相机画面不匹配' if key in self.regions
                    else '尚无该硬件的全息标定 ROI'))
        w.ccdDetailCalibrationTargetButton.setEnabled(bool(selected and selected.target))
        w.ccdDetailCalibrationFovButton.setEnabled(bool(selected and selected.fov))
        polygons = []
        centers = []
        for check,items,color in zip(self.compare_checks,self.visible_comparisons,('#c1a892','#92cc78')):
            if check.isChecked():
                polygons.extend((r.target,color,QtCore.Qt.DashDotLine,check.text()+' · '+key.upper())
                                for key,r in items.items() if self.shows(key,'target'))
                polygons.extend((r.fov,color,QtCore.Qt.DashLine,check.text()+'外围视野 · '+key.upper())
                                for key,r in items.items() if r.fov and self.shows(key,'fov'))
        for key,color,style in (('slm1','#ff6262',QtCore.Qt.SolidLine),
                                ('slm2','#39d4ff',QtCore.Qt.DashLine),
                                ('dmd','#ffe565',QtCore.Qt.DotLine),
                                ('dual','#d8a1ff',QtCore.Qt.DashDotLine)):
            r = self.visible.get(key)
            if r is None:
                continue
            suffix = ' · '+('SLM1+SLM2' if key=='dual' else key.upper())
            auxiliary = QtCore.Qt.DashDotLine if key == 'slm2' else QtCore.Qt.DashLine
            if self.shows(key, 'target'):
                polygons.append((r.target,color,style,r.label+('（外推估算）' if r.estimated else '')+suffix))
                if key in HARDWARE_ROIS:
                    centers.append((r.center,color,6.+3*HARDWARE_ROIS.index(key)))
                if r.score is not None:
                    polygons.append((r.score,'#00dd99',auxiliary,r.score_label+suffix))
            if self.shows(key, 'fov') and r.fov is not None:
                polygons.append((r.fov,'#ffb020',auxiliary,f'外围视野 ×{r.scale:g}'+suffix))
        for key in HARDWARE_ROIS:
            r = self.visible_preliminary.get(key)
            if r is None or key in self.visible:
                continue
            color = {'slm1':'#ff9b9b','slm2':'#7fdcff','dmd':'#ffef9e'}[key]
            dashed = QtCore.Qt.DashLine
            if self.shows(key, 'target'):
                polygons.append((r.target,color,dashed,r.label+('（外推估算）' if r.estimated else '')+' · '+key.upper()))
            if self.shows(key, 'fov') and r.fov is not None:
                polygons.append((r.fov,'#ffc86b',dashed,f'外围视野 ×{r.scale:g} · {key.upper()}'))
        axes = None
        if selected is not None and selected.axes and self.shows(self.selected, 'target'):
            axes = selected.axes
        elif selected is None:
            candidates = []
            if self.config is not None and self.config.mode in self.visible:
                candidates.append(self.config.mode)
            candidates.extend(k for k in HARDWARE_ROIS if k != self.selected)
            for key in candidates:
                region = self.visible.get(key)
                if region is not None and region.axes and self.shows(key, 'target'):
                    axes = region.axes
                    break
        self.target = selected.target if selected is not None else None
        self.fov = selected.fov if selected is not None else None
        self.score = selected.score if selected is not None else None
        self.axes = axes
        view = self.detail.view
        if polygons != view.calibration_polygons or axes != view.calibration_axes or centers != view.calibration_centers:
            view.set_calibration_polygons(polygons,axes,centers)
        self.update_thumbnail()

    def coarse_alignment(self):
        from ..holography.alignment import coarse_roi_moves,local_axes,panel_axes
        w = self.window
        controller = w.holography
        config = controller.ensure_dialog().values()
        self.refresh()
        regions = {**self.visible_preliminary, **self.visible}
        def ready():
            return w.camera_ready and not controller.active and all(
                key in w.devices and w.transform_editable(key) for key in HARDWARE_ROIS)
        if not self.coarse_button.isEnabled() or not ready():
            raise ValueError('请连接三台显示设备与 CCD，暂停播放，并确认三组 ROI 均有方向标定。')
        hardware = controller.hardware_signature(include_illumination=False)
        try:
            dmd,layers = coarse_roi_moves(config,hardware,{k:r.matrix for k,r in regions.items()},
                                          {k:r.center for k,r in regions.items()},
                                          centered={k for k,r in regions.items() if r.centered})
        except np.linalg.LinAlgError as exc:
            raise ValueError('已有 ROI 的方向矩阵不可用，请重新测量。') from exc
        moves = {'dmd':dmd, **{k:r['delta_panel_px'] for k,r in layers.items()}}
        lines = []
        original = read_values(w)
        changes = {}
        devices = []
        for key,(x,y) in moves.items():
            line = f'{key.upper()} 加载区域 ΔX / ΔY {x:+d} / {y:+d} px'
            values = {key+'Offset'+axis+'SpinBox':original[key+'Offset'+axis+'SpinBox']+d
                      for axis,d in zip('XY',(x,y))}
            if any(not getattr(w,name).minimum()<=v<=getattr(w,name).maximum() for name,v in values.items()):
                raise ValueError(key.upper()+' 的粗对准结果超出设备偏移设置范围。')
            if key in layers:
                row = layers[key]
                values.update(row['orientation'])
                angle = values[key+'RotationSpinBox']
                flips = '、'.join(label for side,label in [('Horizontal','横翻'),('Vertical','竖翻')]
                                 if values[key+side+'FlipCheckBox'])
                line += f'，方向 {angle:g}°'+(' '+flips if flips else '')
                if row['rotation_blocked']:
                    line += f'<br><b style="color:#b42318">{key.upper()} 旋转后超出面板，仅补偿中心，请粗调本片方向。</b>'
                dx,dy = row['remaining_ccd_px']
                if np.hypot(dx,dy)>config.align_tolerance_px:
                    axes = '/'.join(a for a,b in zip('XY',row['limited_axes']) if b)
                    line += (f'<br><b style="color:#b42318">{axes} 剩余偏差：粗调 {key.upper()}，'
                             f'使光斑在原始 CCD 上移动 ({-dx:+.1f}, {-dy:+.1f}) px。</b>')
            lines.append(line)
            if any(value != original[name] for name,value in values.items()):
                devices.append(key)
                changes.update(values)
        summary = '<br>'.join(lines)
        after = geometric_identity(hardware)
        after['settings'].update(changes)
        predictions = {}
        for key,move in moves.items():
            r = regions[key]
            if key=='dmd':
                jac = local_axes(r.matrix) @ panel_axes(original,key).T
                delta = np.array(move)+([original[key+'Offset'+axis+'SpinBox'] for axis in 'XY'] if r.centered else 0)
                center = np.asarray(r.center)+jac@delta
                linear = np.eye(2)
            else:
                row = layers[key]
                jac = row['response_ccd_per_panel_px']
                center = row['center_ccd_px']+jac@move
                linear = jac@panel_axes(after['settings'],key)@panel_axes(original,key).T@np.linalg.inv(jac)
            quad = (np.asarray(r.target)-r.center)@linear.T+center
            predictions[key] = Region.measured(after,r.shape,quad,center,'补偿预测框')
        if changes:
            if QtWidgets.QMessageBox.question(w,'按已有 ROI 粗对准',summary+
                    '<br><br>按 1:1 光路估算。将这些偏移和方向应用到加载区域？') != QtWidgets.QMessageBox.Yes:
                return
            if not ready() or geometric_identity(hardware)!=geometric_identity(controller.hardware_signature(include_illumination=False)):
                raise ValueError('设备状态或位置已变化，请重新计算粗对准。')
            try:
                with controller.applied_panel_settings(original,changes,devices):
                    pass
            except Exception as exc:
                raise ValueError(f'粗对准应用失败：{exc}') from exc
        self.history = {key:regions[key] for key in moves}
        self.predictions = predictions
        self.coarse_tolerance = config.align_tolerance_px
        self.cache_key = None
        self.coarse_summary.setText('上次 ROI 粗对准（估算，需复测）<br>'+summary)
        self.coarse_summary.show()
        self.refresh()

    def focus(self, outer):
        self.refresh()
        selected = self.selected_region()
        if selected is None:
            raise ValueError('请先选择与当前帧匹配的标定 ROI。')
        polygon = selected.fov if outer else selected.target
        if not polygon:
            raise ValueError(('所选硬件的聚焦估算没有外围视野数据。' if outer else '所选硬件没有目标 ROI 数据。')
                             if selected.preliminary else
                             ('所选硬件的标定没有外围视野数据。' if outer else '所选硬件没有目标 ROI 数据。'))
        row = self.roi_list.rows.get(self.selected)
        if row is not None:
            check = row.fov if outer else row.target
            if not check.isEnabled():
                raise ValueError('所选硬件的标定没有外围视野数据。' if outer else '所选硬件没有目标 ROI 数据。')
            check.setChecked(True)
        for check,items in zip(self.compare_checks,self.visible_comparisons):
            if items.get(self.selected) is selected:
                check.setChecked(True)
        self.detail.view.focus_polygon(polygon)
