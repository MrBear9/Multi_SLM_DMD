"""Target sizing, observation settings and geometry profiles for the child UI."""
from dataclasses import replace
import json
import copy
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from ..holography.config import HolographyConfig
from ..holography.geometry import observation_matrix, project, roi_info, signature, validate_profile, validate_pattern_profile
from ..holography.target import prepare_target, image_job
from ..holography.camera import rectify


CONTROLS = {
    'array_mode': ('arrayModeComboBox', ('direct', 'optimized', 'split', 'full')),
    'array_count': ('alignmentArrayComboBox', (0, 81, 25, 49)),
    'direct_kernel': ('direct_kernel', ('legacy','fftfreq','both')),
    'slm1_lut_source': ('slm1_lut_source', ('model','ideal','measured')),
    'slm2_lut_source': ('slm2_lut_source', ('model','ideal','measured')),
    'lut_split': ('lut_split', ('vertical','horizontal')),
    'geometry_detector': ('geometry_detector', ('spot','ring')),
    'geometry_probe': ('geometry_probe', ('focus','disk','axicon')),
    'geometry_assistance': ('geometryAssistanceComboBox', ('automatic','manual','on_failure')),
    'initialization': ('initialization', ('random','gs')),
    'target_kind': ('target_kind', ('file','cross','frame','asymmetric')),
    'image_region': ('imageRegionComboBox', ('full','center','configured')),
    'target_fit': ('targetFitModeComboBox', ('contain','cover','stretch')),
    'reference_source': ('referenceSourceComboBox', ('slm','dmd','custom')),
    'sizing_mode': ('targetSizingModeComboBox', ('reference','manual')),
    'reference_width': ('referenceWidthSpinBox', None),
    'reference_height': ('referenceHeightSpinBox', None),
    'reference_pitch_um': ('referencePitchSpinBox', None),
    'reference_physical_width_um': ('customWidthSpinBox', None),
    'reference_physical_height_um': ('customHeightSpinBox', None),
    'reconstruction_scale': ('reconstructionScaleSpinBox', None),
    'camera_optical_path': ('cameraOpticalPathComboBox', ('direct','relay','unsupported')),
    'camera_profile': ('cameraProfileComboBox', ('connected','toup','dvp')),
    'sensor_pitch_x_um': ('sensorPitchSpinBox', None),
    'binning_x': ('binningXSpinBox', None), 'binning_y': ('binningYSpinBox', None),
    'relay_magnification': ('relayMagnificationSpinBox', None),
    'magnification_source': ('magnificationSourceComboBox', ('manual','calibrated')),
    'geometry_mapping': ('geometryMappingComboBox', ('similarity','affine','perspective')),
    'geometry_pattern': ('geometryPatternComboBox', ('sequential','asymmetric')),
    'geometry_tolerance': ('geometryToleranceSpinBox', None),
}
STORED_FIELDS = {'sensor_pitch_y_um', 'geometry_search_roi', 'lut_profiles', 'lut_roi', 'geometry_method', 'direct_center_roi'}
CUSTOM_SIZE = ('reference_physical_width_um', 'reference_physical_height_um')


class HolographySettings(QtCore.QObject):
    def __init__(self, ui):
        super().__init__(ui)
        self.ui = u = ui
        self.profile = {}
        self.aligned = {}
        self.registration_frame = None
        self.pending = None
        self.can_apply = False
        self.raw_path = None
        self.loading = False
        self.last_geometry_signature = None
        self.preview_timer = QtCore.QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.update_target)
        # Keep the editable optical presets intact while displaying file-derived dimensions.
        self.task_dimensions = []
        for field in (u.output_width, u.output_height):
            grid = u.samplingParametersGrid
            label = QtWidgets.QLabel(u)
            grid.addWidget(label, *grid.getItemPosition(grid.indexOf(field)))
            label.hide()
            self.task_dimensions.append(label)
        for key, (name, choices) in CONTROLS.items():
            control = getattr(u,name)
            signal = control.currentIndexChanged if choices else control.valueChanged
            signal.connect(lambda _, k=key: self.changed(k))
            if not choices:
                control.setMinimum(1 if key in ('reference_width','reference_height','binning_x','binning_y') else .001)
        for name in ('mode','slm1_width','slm1_height','slm1_pitch_um','slm2_width','slm2_height',
                     'slm2_pitch_um','target_width_um','target_height_um','wavelength_nm',
                     'slm1_distance_mm','slm2_distance_mm','inter_slm_mm','gray_inverted','output_width','output_height',
                     'geometry_independent_range','geometry_width_um','geometry_height_um'):
            control = getattr(u,name)
            signal = (control.currentIndexChanged if isinstance(control,QtWidgets.QComboBox) else
                      control.toggled if isinstance(control,QtWidgets.QCheckBox) else control.valueChanged)
            signal.connect(lambda _, k=name: self.changed(k))
        for name in ('geometry_axicon_period_um','geometry_probe_radius_um','checker_cell_px','checker_columns','checker_rows'):
            getattr(u,name).valueChanged.connect(lambda _: self.changed())
        for name in ('camera_center_x','camera_center_y','camera_angle_deg','camera_pitch_um','camera_flip_x','camera_flip_y'):
            control = getattr(u,name)
            signal = control.toggled if isinstance(control,QtWidgets.QCheckBox) else control.valueChanged
            signal.connect(self.manual_changed)
        u.target.textChanged.connect(lambda _: self.preview_timer.start(150))
        for field in (u.direct_roi_width,u.direct_roi_height):
            field.setKeyboardTracking(False)
        for signal in (u.operation.currentIndexChanged,u.seed_result.textChanged,u.score_border_px.valueChanged,
                       u.direct_full_panel.toggled,u.direct_distance_mm.valueChanged,
                       u.direct_scan.toggled,u.direct_start_um.valueChanged,u.direct_stop_um.valueChanged,
                       u.direct_roi_width.valueChanged,u.direct_roi_height.valueChanged):
            signal.connect(self.roi_changed)
        u.geometryStartButton.clicked.connect(lambda: u.guarded(lambda: u.controller.start('dot_array')))
        u.matchTargetPhysicalButton.clicked.connect(self.match_target_physical)
        u.matchGeometryRangeButton.clicked.connect(self.match_geometry_range)
        u.applyGeometryButton.clicked.connect(lambda: u.guarded(self.apply_profile))
        u.showTargetRoiCheckBox.toggled.connect(self.update_camera)
        u.show_observation_fov.toggled.connect(self.update_camera)
        u.observation_fov_scale.valueChanged.connect(self.update_camera)
        u.rectifyTargetCheckBox.toggled.connect(self.select_camera_view)
        for name in ('targetDesignViewComboBox','cameraDesignViewComboBox'):
            getattr(u,name).setEnabled(True)
        u.targetDesignViewComboBox.currentIndexChanged.connect(u.refresh_previews)
        u.cameraDesignViewComboBox.currentIndexChanged.connect(self.update_camera)
        u.showTargetRoiCheckBox.setEnabled(True)
        u.showTargetRoiCheckBox.setChecked(True)
        u.targetDesignViewComboBox.setCurrentIndex(2)
        u.rectifyTargetCheckBox.setEnabled(True)
        u.geometryProfileComboBox.clear()
        u.geometryProfileComboBox.addItem('当前光路 · 未应用标定')
        u.geometryProfileComboBox.setEnabled(False)
        self.changed()

    def values(self):
        result = {'geometry_profile':self.profile, 'geometry_method':self.saved_geometry_method, 'sensor_pitch_y_um':self.sensor_y_um,
                  'geometry_search_roi':self.search_roi,
                  'lut_profiles':copy.deepcopy(self.lut_profiles),'lut_roi':copy.deepcopy(self.lut_roi)}
        for key, (name, choices) in CONTROLS.items():
            control = getattr(self.ui,name)
            result[key] = choices[control.currentIndex()] if choices else control.value()
        result['direct_center_roi'] = self.legacy_center_roi if result['image_region'] == 'configured' else result['image_region'] == 'center'
        result.update(zip(CUSTOM_SIZE,self.custom_size_um))
        return result

    def set_values(self, config):
        self.loading = True
        try:
            self.native_pitch = min(getattr(config, k+'_pitch_um') for k in config.active_slms)
            self.registration_frame = None
            self.legacy_center_roi = config.direct_center_roi
            self.legacy_direct_scope = config.operation == 'direct' and config.image_region == 'configured' and config.direct_full_panel
            self.saved_geometry_method = config.geometry_method
            self.aligned = {}
            self.profile = dict(config.geometry_profile)
            self.lut_profiles = copy.deepcopy(config.lut_profiles)
            self.lut_roi = copy.deepcopy(config.lut_roi)
            self.search_roi = dict(config.geometry_search_roi)
            self.sensor_y_um = config.sensor_pitch_y_um
            # Preserve exact physical values in previously saved configurations.
            # Only an explicit pixel/pitch edit recomputes them from UI values.
            self.custom_size_um = [getattr(config,key) for key in CUSTOM_SIZE]
            for key, (name, choices) in CONTROLS.items():
                control, value = getattr(self.ui,name), getattr(config,key)
                if key in CUSTOM_SIZE:
                    value /= config.reference_pitch_um
                with QtCore.QSignalBlocker(control):
                    if choices:
                        control.setCurrentIndex(choices.index(value))
                    else:
                        control.setValue(value)
        finally:
            self.loading = False

    def changed(self, key=None):
        if self.loading or not hasattr(self.ui,'settings'):
            return
        if key == 'image_region':
            if self.ui.task == 'direct' and self.ui.imageRegionComboBox.currentIndex() != 2:
                self.legacy_direct_scope = False
            if self.ui.imageRegionComboBox.currentIndex() == 1:
                self.ui.targetDesignViewComboBox.setCurrentIndex(1)
                if not self.ui.comparing:
                    self.ui.previewTabs.setCurrentWidget(self.ui.targetPreviewGroup)
            self.update_controls()
            self.roi_changed()
            return
        u = self.ui
        self.loading = True
        try:
            camera_read = False
            if key in (*CUSTOM_SIZE,'reference_pitch_um'):
                self.custom_size_um = [getattr(u,CONTROLS[k][0]).value()*u.referencePitchSpinBox.value() for k in CUSTOM_SIZE]
            if key == 'sensor_pitch_x_um':
                self.sensor_y_um = u.sensorPitchSpinBox.value()
            if key == 'camera_profile':
                camera_read = self.read_camera()
            if key == 'magnification_source' and u.magnificationSourceComboBox.currentIndex()==0:
                self.profile = {}
                u.mapping_confirmed.setChecked(False)
            config = u.values().resolve_target_size()
            if key in ('mode', 'slm1_pitch_um', 'slm2_pitch_um'):
                pitch = min(getattr(config, k+'_pitch_um') for k in config.active_slms)
                if u.sampling_um.value() == self.native_pitch:
                    with QtCore.QSignalBlocker(u.sampling_um):
                        u.sampling_um.setValue(pitch)
                    config.sampling_um = pitch
                self.native_pitch = pitch
            reference = config.reference_size()
            if config.reference_source == 'custom':
                pixel_note = f'自定义 {u.customWidthSpinBox.value():g} × {u.customHeightSpinBox.value():g} px × {config.reference_pitch_um:g} μm/px；'
            else:
                pixel_note = ''
            if config.sizing_mode == 'reference':
                for name in ('target_width_um','target_height_um'):
                    with QtCore.QSignalBlocker(getattr(u,name)):
                        getattr(u,name).setValue(getattr(config,name))
            prefix = (f'参考 {reference[0]:g} × {reference[1]:g} μm × {config.reconstruction_scale:g} → '
                      if config.sizing_mode=='reference' else f'参考 {reference[0]:g} × {reference[1]:g} μm；手动指定 ')
            u.targetSizeFormulaLabel.setText(pixel_note + prefix +
                f'目标 {config.target_width_um:g} × {config.target_height_um:g} μm '
                f'（{config.target_width_um/1000:g} × {config.target_height_um/1000:g} mm）')
            if not config.native_image and config.operation != 'direct':
                self.show_sampling(config)
            mag = config.relay_magnification if config.camera_optical_path == 'relay' else 1.
            px = config.sensor_pitch_x_um*config.binning_x/max(mag,1e-9)
            py = config.sensor_pitch_y_um*config.binning_y/max(mag,1e-9)
            if (key in ('sensor_pitch_x_um','sensor_pitch_y_um','binning_x','binning_y',
                       'relay_magnification','camera_optical_path') or camera_read) and not self.profile:
                with QtCore.QSignalBlocker(u.camera_pitch_um):
                    u.camera_pitch_um.setValue(px)
                u.mapping_confirmed.setChecked(False)
            u.imagingFormulaLabel.setText(f'目标平面 {config.target_width_um/1000:g} × {config.target_height_um/1000:g} mm；'
                f'CCD 成像倍率 {mag:g} → 像尺寸 {config.target_width_um*mag/1000:g} × {config.target_height_um*mag/1000:g} mm；'
                f'名义占用 {config.target_width_um/px:.1f} × {config.target_height_um/py:.1f} px。'
                '应用标定后使用实测矩阵，不再叠乘倍率；非原生分辨率请核对总采样倍率。')
            square = abs(config.sensor_pitch_x_um-config.sensor_pitch_y_um)<1e-6
            u.sensorPitchNoteLabel.setText('方形像元 · X / Y 共用' if square else
                f'读取值：X {config.sensor_pitch_x_um:g} / Y {config.sensor_pitch_y_um:g} μm（非方形）')
            current_signature = signature(config)
            if self.aligned and key == 'mode':
                if any(self.profile is item for item in self.aligned.values()):
                    self.profile = {}
                    with QtCore.QSignalBlocker(u.magnificationSourceComboBox):
                        u.magnificationSourceComboBox.setCurrentIndex(0)
                self.pending = self.aligned.get(config.mode)
            if self.last_geometry_signature is not None and current_signature != self.last_geometry_signature:
                u.mapping_confirmed.setChecked(False)
            self.last_geometry_signature = current_signature
            self.update_bandwidth(config)
            rect=self.search_roi.get('roi')
            u.geometrySearchLabel.setText('搜索：整个原始画面' if not rect else
                f"搜索 ROI：({rect['x']}, {rect['y']})，{rect['width']}×{rect['height']} px；需包含全部定位点")
        finally:
            self.loading = False
        u.update_grid_report()
        self.update_profile_status()
        self.update_controls()
        self.preview_timer.start(150)
        self.update_camera()
        self.ui.lut_panel.refresh()

    def update_bandwidth(self, config):
        from ..holography.sparse import prepare_probe
        if config.mode == 'dual':
            text = '请选择单片 SLM 标定。'
        else:
            try:
                layer = config.dot_probe()
                for probe in layer.calibration_probes():
                    prepare_probe(probe, shifted=bool(config.array_count))
                h,w = layer.shape(layer.mode)
                text = (f'点阵口径 {w}×{h} px · 跨度 {layer.target_width_um:g}×{layer.target_height_um:g} μm。'
                        f'目标 {config.target_width_um:g}×{config.target_height_um:g} μm。')
                if layer.target_width_um < config.target_width_um or layer.target_height_um < config.target_height_um:
                    text += '目标边缘为外推估算。'
                text += ('先采集整幅点阵，再用第二幅点阵核验方向。' if config.array_count else
                         '25 点确定方向，49 点拟合，9×9 独立验证。')
            except ValueError as exc:
                text = str(exc)
        self.ui.geometryRangeNote.setText(text)
        self.ui.bandwidthLabel.setText(text)

    def fit_geometry_range(self):
        from ..holography.geometry_limits import bandwidth_report
        c=self.ui.values().resolve_target_size();r=bandwidth_report(c);u=self.ui
        if r['fits']:
            return
        if min(r['safe_width_um'],r['safe_height_um'])<max(u.geometry_width_um.minimum(),u.geometry_height_um.minimum()):
            raise ValueError('即使目标缩到中心，当前口径与距离仍无法满足采样限制；请减小有效口径或调整实际传播距离。')
        with QtCore.QSignalBlocker(u.geometry_independent_range), QtCore.QSignalBlocker(u.geometry_width_um), QtCore.QSignalBlocker(u.geometry_height_um):
            u.geometry_independent_range.setChecked(True)
            u.geometry_width_um.setValue(r['safe_width_um'])
            u.geometry_height_um.setValue(r['safe_height_um'])
        self.changed()
        u.log.appendPlainText('已缩小局部标定探测范围并保留 2% 余量；重建目标尺寸未改变。完整目标边缘须另外验证通过。')

    def match_target_physical(self):
        u=self.ui
        with QtCore.QSignalBlocker(u.targetSizingModeComboBox), QtCore.QSignalBlocker(u.reconstructionScaleSpinBox):
            u.targetSizingModeComboBox.setCurrentIndex(0)
            u.reconstructionScaleSpinBox.setValue(1.)
        self.changed()

    def match_geometry_range(self):
        u=self.ui;c=u.values().resolve_target_size()
        with QtCore.QSignalBlocker(u.geometry_independent_range), QtCore.QSignalBlocker(u.geometry_width_um), QtCore.QSignalBlocker(u.geometry_height_um):
            u.geometry_independent_range.setChecked(True)
            u.geometry_width_um.setValue(c.target_width_um)
            u.geometry_height_um.setValue(c.target_height_um)
        self.changed()

    def read_camera(self):
        u = self.ui
        selected = u.cameraProfileComboBox.currentIndex()
        parameters = getattr(u.controller.window,'camera_parameters',{})
        identity = parameters.get('camera',{})
        pitch = identity.get('pixel_size_um') if selected == 0 else [3.76,3.76] if selected == 1 else None
        if pitch and len(pitch) == 2 and min(pitch) > 0:
            with QtCore.QSignalBlocker(u.sensorPitchSpinBox):
                u.sensorPitchSpinBox.setValue(pitch[0])
            self.sensor_y_um = pitch[1]
            u.cameraProfileComboBox.setToolTip('SDK 像元已读取；请核对当前分辨率及 Binning。' if selected==0 else 'IUC26000KMA 规格预设：3.76 μm；连接相机时可选择 SDK 读取。')
            geometry = parameters.get('geometry',{}) if selected == 0 else {}
            if geometry:
                factor = geometry.get('hardware_binning',1)*geometry.get('software_binning',1)
                # Lower-resolution SDK modes may also change effective sampling;
                # do not silently derive it from rounded resolution ratios.
                for name in ('binningXSpinBox','binningYSpinBox'):
                    with QtCore.QSignalBlocker(getattr(u,name)):
                        getattr(u,name).setValue(factor)
                if geometry.get('resolution_index',0):
                    u.log.appendPlainText('相机使用非原生分辨率：请核对总采样倍率；几何标定以实测坐标为准。')
            return True
        else:
            u.cameraProfileComboBox.setToolTip('当前 SDK 未提供像元尺寸；保留手动值，请查相机规格。DVP 不自动套用 4 μm。')
            u.log.appendPlainText('未读取到该相机的像元尺寸，保留手动值，请核对规格。')
            return False

    def manual_changed(self, *_):
        if self.loading:
            return
        if self.profile:
            self.profile = {}
            with QtCore.QSignalBlocker(self.ui.magnificationSourceComboBox):
                self.ui.magnificationSourceComboBox.setCurrentIndex(0)
            self.ui.log.appendPlainText('手动修改映射：已退出实测矩阵，请重新确认或应用标定文件。')
        self.update_profile_status()
        self.ui.update_actions()
        self.update_camera()

    def update_controls(self):
        u = self.ui
        running = u.controller.active
        reference = u.referenceSourceComboBox.currentIndex()
        automatic = u.targetSizingModeComboBox.currentIndex()==0
        for name in ('referenceWidthSpinBox','referenceHeightSpinBox'):
            getattr(u,name).setEnabled(reference==1)
        u.referencePitchSpinBox.setEnabled(reference in (1,2))
        for name in ('customWidthSpinBox','customHeightSpinBox'):
            getattr(u,name).setEnabled(reference==2)
        for name in ('target_width_um','target_height_um'):
            getattr(u,name).setEnabled(not automatic)
        u.reconstructionScaleSpinBox.setEnabled(automatic)
        u.relayMagnificationSpinBox.setEnabled(u.cameraOpticalPathComboBox.currentIndex()==1)
        u.geometryStartButton.setEnabled(not running and u.mode.currentIndex()!=2 and u.cameraOpticalPathComboBox.currentIndex()!=2)
        u.geometryStartButton.setToolTip('自动模式依次用 25 点定向、49 点拟合、9×9 独立验证。指定单一点数时沿用原两幅点阵流程。')
        u.geometryLoadButton.setEnabled(not running)
        u.geometrySaveButton.setEnabled(not running and bool(self.pending or self.profile))
        u.inspectRegistrationButton.setVisible(self.registration_frame is not None and
                                               (self.pending or {}).get('kind')=='target_registration')
        u.applyGeometryButton.setEnabled(not running and self.can_apply)
        u.group1.setEnabled(True)  # Capture parameters also govern the geometry button.
        u.cameraCenterButton.setEnabled(not running)
        file_target=u.task=='direct' or u.target_kind.currentIndex()==0
        for name in ('target','targetBrowse'):
            getattr(u,name).setVisible(file_target)
            getattr(u,name).setEnabled(file_target)
        seeded = u.task == 'feedback' and bool(u.seed_result.text().strip()) and u.mode.currentIndex() != 2
        imported = file_target and u.task in ('direct', 'generate', 'feedback') and not seeded
        legacy_direct = u.task == 'direct' and self.legacy_direct_scope
        u.imageRegionComboBox.setItemText(2, '沿用旧版尺寸' if legacy_direct else '使用光路设置尺寸')
        u.direct_full_panel.setVisible(u.task == 'direct' and (u.imageRegionComboBox.currentIndex() != 2 or legacy_direct))
        for field in (u.imageRegionLabel, u.imageRegionComboBox):
            field.setVisible(imported)
        roi = imported and u.imageRegionComboBox.currentIndex() == 1
        for field in (u.direct_roi_width, u.direct_roi_height):
            field.setVisible(roi)
            field.setEnabled(roi)
        for field in (u.targetFitModeComboBox,u.targetFitModeComboBoxCaption):
            field.setVisible(file_target and u.task!='direct' and not seeded and
                             (not imported or u.imageRegionComboBox.currentIndex()==2))
        u.score_border_px.setVisible(bool(u.seed_result.text()) or u.task=='registration')
        u.score_border_pxLabel.setVisible(not u.score_border_px.isHidden())
        u.update_actions()

    def current_hardware(self):
        w = self.ui.controller.window
        return self.ui.controller.hardware_signature() if getattr(w,'camera_ready',False) else None

    def alignment_applied(self, profiles):
        # Alignment changes the actual offsets. Never keep using a pre-shift mapping.
        self.aligned = profiles
        self.profile = {}
        self.pending = self.registration_frame = None
        with QtCore.QSignalBlocker(self.ui.magnificationSourceComboBox):
            self.ui.magnificationSourceComboBox.setCurrentIndex(0)
        self.ui.mapping_confirmed.setChecked(False)
        self.ui.log.appendPlainText('两片补偿位置均已通过 81 点验证。第三页叠加各设备 ROI，方向以 SLM2 为准，切换到单片可核对并应用对应标定。')
        self.changed()

    def profile_config(self):
        """Preview the measured span before an explicit single-layer apply."""
        c = self.ui.values().resolve_target_size()
        if self.pending and self.pending is self.aligned.get(c.mode) and self.pending is not self.profile:
            measured = self.pending['signature']
            distance = c.mode+'_distance_mm'
            c = replace(c,sizing_mode='manual',target_width_um=measured['target_width_um'],
                        target_height_um=measured['target_height_um'],**{distance:measured[distance]})
        return c

    def roi_changed(self, *_):
        if not self.loading:
            if self.sender() is self.ui.seed_result:
                self.update_controls()
            self.ui.update_direct_summary()
            self.preview_timer.start(150)
            self.update_camera()

    def preview_config(self):
        c = self.profile_config()
        # Opening point calibration from Direct-SGD must keep its physical ROI visible.
        if c.operation=='geometry' and self.ui.generationMethod.currentIndex()==1:
            c = replace(c,operation='direct')
        if c.operation == 'direct' and c.image_region == 'full' and c.target:
            return image_job(c)
        if c.native_image and c.target:
            return image_job(c)
        return c

    def uses_native_preview(self):
        u = self.ui
        return (u.target_kind.currentIndex() == 0 and u.imageRegionComboBox.currentIndex() != 2
                and (u.task == 'generate' or (u.task == 'feedback'
                     and (u.mode.currentIndex() == 2 or not u.seed_result.text().strip()))))

    def preview_mapping(self):
        config = self.preview_config()
        if self.aligned and config.mode=='dual' and config.operation=='alignment':
            # SLM2 is the output-side reference, never a dual-layer calibration.
            profile = self.aligned['slm2']
            config = config.alignment_target('slm2')
            measured = profile['signature']
            config = replace(config,target_width_um=measured['target_width_um'],target_height_um=measured['target_height_um'])
            if config.array_focus_scan and 'focus_distance_mm' in profile:
                config.slm2_distance_mm = profile['focus_distance_mm']
            return config, profile, True
        return config, self.pending or self.profile, False

    def show_profile(self, profile, path=None):
        if profile.get('schema') not in (1,2) or profile.get('kind') not in ('holography_geometry','slm_pattern_geometry','target_registration'):
            raise ValueError('请选择本窗口保存的 geometry.json 或 registration.json。')
        self.registration_frame = None
        if profile.get('kind')=='target_registration':
            candidate = Path(path).parent/'captures'/'reference'/'raw.npy' if path else None
            self.registration_frame = candidate if candidate and candidate.is_file() and candidate.with_suffix('.json').is_file() else None
            self.raw_path = self.registration_frame
        self.pending = profile
        if profile.get('kind')=='target_registration':
            self.ui.cameraDesignViewComboBox.setCurrentIndex(1)
        self.update_profile_status()
        self.update_controls()
        self.update_camera()

    def update_profile_status(self):
        u = self.ui
        self.can_apply = False
        for label in (u.measuredCenter, u.measuredPitch, u.measuredOrientation,
                      u.measuredSize, u.measuredFrame, u.measuredError):
            label.setText('—')
        for label in (u.geometryErrorDisplay, u.roiPhysicalSizeDisplay, u.roiCameraBoundsDisplay,
                      u.calibratedSamplingDisplay, u.geometryCoverageDisplay):
            label.clear()
        u.geometryProfileComboBox.setItemText(0,'当前光路 · 未应用标定')
        u.measuredSizeTitle.setText('目标物理尺寸')
        u.measuredFrameTitle.setText('原始帧与目标覆盖率')
        try:
            config, profile, aligned = self.preview_mapping()
            if not profile:
                u.geometryStatusDisplay.setText('未应用标定 · 可使用手动映射')
                u.measuredStatus.setText('暂无实测结果 · 请在「几何标定」完成标定或载入标定文件。')
                return
            checker = profile.get('kind')=='slm_pattern_geometry'
            registered = profile.get('kind')=='target_registration'
            local = checker and not profile.get('target_plane_assumption')
            if local:
                width,height = profile['panel_size_um']
                target = config
                config = replace(config,target_width_um=width,target_height_um=height)
            if local or not profile.get('validated'):
                # Keep the original diagnostic readout for a partial or failed calibration.
                info = roi_info(profile['matrix'],config,profile['raw_shape'])
            else:
                info = validate_profile(profile,config,hardware=self.current_hardware())
            size = f'{config.target_width_um:g} × {config.target_height_um:g} μm'
            u.roiPhysicalSizeDisplay.setText(size)
            u.roiCameraBoundsDisplay.setText(' / '.join(f'{x:.1f}' for x in info['bounds'])+' px（xmin/ymin/xmax/ymax）')
            u.calibratedSamplingDisplay.setText(' × '.join(f'{x:.4g}' for x in info['sampling_um'])+' μm/px（中心）')
            applied = profile == self.profile
            state = '已应用实测映射' if applied else '验证通过 · 待应用'
            if registered:
                from ..holography.target_registration import score_slices
                shape = profile['reference_shape']
                y,x = score_slices(shape,profile['score_border_px'],shape,profile.get('target_roi'))
                error = f"中位误差 {profile['median_error_px']:.2f} px"
                u.geometryErrorDisplay.setText(f"{profile['inliers']} 个纹理内点 · "+error)
                coverage = f"完整目标覆盖 {info['coverage']:.0%} · 评分 ROI {x.stop-x.start}×{y.stop-y.start} px"
                state = '目标图配准 · '+state+' · 物理尺度需独立核验'
            else:
                errors = np.asarray(profile['validation_errors_px'],float)
                error = f'RMS {np.sqrt(np.mean(errors**2)):.3f} / 最大 {errors.max():.3f} px' if errors.size else '—'
                u.geometryErrorDisplay.setText('独立验证 '+error)
                coverage = f"完整目标覆盖 {info['coverage']:.2%} · "+(
                    '边缘实测通过' if profile.get('target_validation',{}).get('passed') else '边缘未验证')
                if checker:
                    coverage = f"SLM 面外推框在 CCD 内 {info['coverage']:.2%}"
                    state = ('棋盘格局部验证通过 · 待确认目标平面 1:1 假设' if local else
                             '棋盘格映射 · '+state+' · 假设目标平面 1:1，完整边缘未验证')
                elif aligned:
                    state = '完整光路对准 · SLM2 输出侧预览 · 可切换到单片核对并应用'
                elif profile is self.aligned.get(config.mode) and profile is not self.profile:
                    state = f'待应用对准结果 · 同步实测范围 {size} 和距离 {getattr(config,config.mode+"_distance_mm"):g} mm'
            orientation = f"{info['rotation_deg']:+.2f}° · "+('镜像' if info['mirrored'] else '无镜像')
            if profile.get('probe_span_um'):
                state += ' · 目标 ROI 外推估算，边缘未实测'
            u.geometryCoverageDisplay.setText(coverage+' · 旋转 '+orientation)
            if not profile.get('validated'):
                validate_profile(profile,config,hardware=self.current_hardware())
            if local:
                validate_pattern_profile(profile,target,hardware=self.current_hardware(),require_assumption=False)
                u.measuredSizeTitle.setText('SLM 面物理尺寸')
                u.measuredFrameTitle.setText('原始帧与外推覆盖率')
            cx,cy = project(profile['matrix'],[[0,0]])[0]
            sx,sy = info['sampling_um']
            h,w = profile['raw_shape']
            u.measuredCenter.setText(f'{cx:.2f} / {cy:.2f} px')
            u.measuredPitch.setText(f'{sx:.5g} / {sy:.5g} μm/px')
            u.measuredOrientation.setText(orientation)
            u.measuredSize.setText(size)
            u.measuredFrame.setText(f"{w} × {h} px · {info['coverage']:.2%}")
            u.measuredError.setText(error)
            u.measuredStatus.setText(state if aligned else config.mode.upper()+' · '+state)
            u.geometryStatusDisplay.setText(state)
            u.geometryProfileComboBox.setItemText(0,'当前光路 · '+('已应用实测映射' if applied else '待应用'))
            self.can_apply = profile is self.pending
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            u.geometryStatusDisplay.setText(str(exc))
            u.measuredStatus.setText('结果不适用 · '+str(exc))
            u.geometryProfileComboBox.setItemText(0,'当前光路 · 结果不适用')

    def apply_profile(self):
        if self.ui.controller.active or self.pending is None:
            raise ValueError('请先完成或载入几何标定。')
        config=self.profile_config()
        if self.pending.get('kind')=='slm_pattern_geometry':
            validate_pattern_profile(self.pending,config,hardware=self.current_hardware(),require_assumption=False)
            message=('将按“SLM 面与目标平面 1:1 对应”的假设应用棋盘格映射，可用于相机回环。\n'
                '这是实测 SLM 面映射，尚未验证目标平面的绝对尺度或完整边缘；请用已知尺寸图案核对。\n'
                '目标尺寸保持不变，不乘 ASM 预留倍率或相机中继倍率。')
            QtWidgets.QMessageBox.warning(self.ui,'棋盘格映射：1:1 平面假设',message)
            self.pending=copy.deepcopy(self.pending)
            self.pending['target_plane_assumption']={'kind':'slm_target_1to1','signature':signature(config)}
            self.ui.log.appendPlainText(message)
        validate_profile(self.pending,config,hardware=self.current_hardware())
        if self.pending is self.aligned.get(config.mode) and self.pending is not self.profile:
            u = self.ui
            current = u.values().resolve_target_size()
            if (current.target_width_um,current.target_height_um) != (config.target_width_um,config.target_height_um):
                with QtCore.QSignalBlocker(u.targetSizingModeComboBox):
                    u.targetSizingModeComboBox.setCurrentIndex(1)
                for name in ('target_width_um','target_height_um'):
                    with QtCore.QSignalBlocker(getattr(u,name)):
                        getattr(u,name).setValue(getattr(config,name))
            distance = config.mode+'_distance_mm'
            if 'configured_distance_mm' not in self.pending:
                with QtCore.QSignalBlocker(getattr(u,distance)):
                    getattr(u,distance).setValue(getattr(config,distance))
            self.changed()
            validate_profile(self.pending,u.values().resolve_target_size(),hardware=self.current_hardware())
        self.profile = self.pending
        self.ui.return_mode = None
        with QtCore.QSignalBlocker(self.ui.magnificationSourceComboBox):
            self.ui.magnificationSourceComboBox.setCurrentIndex(1)
        self.ui.mapping_confirmed.setChecked(True)
        self.ui.cameraDesignViewComboBox.setCurrentIndex(1)
        self.update_profile_status()
        self.update_camera()
        self.ui.update_actions()
        self.ui.log.appendPlainText('已应用目标坐标 → 相机原始像素映射；未更改传感器 ROI。')

    def load_profile(self):
        path,_ = QtWidgets.QFileDialog.getOpenFileName(self.ui,'载入几何标定','','JSON (*.json)')
        if path:
            profile = json.loads(Path(path).read_text(encoding='utf-8'))
            if profile.get('kind') == 'dmd_slm_coordinates':
                self.ui.controller.window.ccd_detail.geometry_overlay.remember_coordinates(profile)
                self.ui.log.appendPlainText('已载入补偿前实测坐标，第三页按当前硬件设置显示。')
                return
            if profile.get('kind') == 'dmd_slm_alignment':
                if profile.get('status') not in ('applied','partial_applied'):
                    raise ValueError('请载入已确认补偿的对准结果。')
                config = self.ui.values().resolve_target_size()
                mode = config.mode
                layers = {key:profile['layers'][key].get('geometry') for key in ('slm1','slm2')}
                staged = all(layers.values())
                if staged:
                    for key,item in layers.items():
                        if item.get('alignment_layer') != key or item['signature']['mode'] != key:
                            raise ValueError('对准结果中的 SLM 归属不一致。')
                    # Older reports retained the DMD grid only in the capture directory.
                    measurement = Path(path).parent/'captures'/'dmd_reference'/'measurement.json'
                    if 'reference_centers_ccd_px' not in profile and measurement.is_file():
                        from ..holography.alignment import dmd_reference_quad
                        try:
                            grid = np.asarray(json.loads(measurement.read_text(encoding='utf-8'))['centers_ccd_px'],float)
                            if grid.shape == (9,9,2) and np.isfinite(grid).all() and np.allclose(grid[4,4],profile['reference_ccd_px']):
                                profile.setdefault('reference_quad_ccd_px',dmd_reference_quad(grid))
                                profile.setdefault('raw_shape',layers['slm1']['raw_shape'])
                                profile['reference_centers_ccd_px'] = grid.reshape(-1,2).tolist()
                        except (ValueError,KeyError,TypeError,OSError):
                            pass
                elif not all(profile['layers'][key].get('verified_quad_ccd_px') for key in layers):
                    raise ValueError('该对准结果缺少完整的复拍边界。')
                self.ui.controller.window.ccd_detail.geometry_overlay.alignment_applied(profile,config)
                if mode == 'dual' or not staged:
                    self.ui.log.appendPlainText('已载入对准参考框，第三页仅显示匹配的设备，未更改计算映射。')
                    return
                self.aligned = layers
                profile = layers[mode]
            self.ui.select_task('registration' if profile.get('kind')=='target_registration' else 'geometry')
            self.show_profile(profile,path)
            self.ui.log.appendPlainText('已载入几何结果，核验后点击应用：'+path)

    def inspect_registration(self):
        path = self.registration_frame
        raw = np.load(path, allow_pickle=False)
        validate_profile(self.pending,self.ui.values().resolve_target_size(),
                         hardware=self.current_hardware(),raw_shape=raw.shape)
        metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        w = self.ui.controller.window
        detail = w.ccd_detail
        latest = detail.latest
        try:
            detail.latest = (raw,metadata[-1] if isinstance(metadata,list) else metadata,None)
            detail.present_latest()
            detail.freeze()
        finally:
            detail.latest = latest
        w.mainTabWidget.setCurrentWidget(w.ccdDetailPage)
        detail.geometry_overlay.sync(self)
        detail.view.fit_image()
        w.raise_()
        w.activateWindow()

    def save_profile(self):
        profile = self.pending or self.profile
        if profile:
            path,_ = QtWidgets.QFileDialog.getSaveFileName(self.ui,'保存几何标定','geometry.json','JSON (*.json)')
            if path:
                Path(path).write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')

    @staticmethod
    def pixmap(array):
        array = np.ascontiguousarray(np.uint8(np.clip(array,0,255)))
        h,w = array.shape
        return QtGui.QPixmap.fromImage(QtGui.QImage(array.data,w,h,array.strides[0],QtGui.QImage.Format_Grayscale8).copy())

    def show_sampling(self, config, error=None):
        u = self.ui
        direct = config.operation == 'direct'
        automatic = config.native_image or direct
        width, height = config.output_width, config.output_height
        source = '光路设置'
        if automatic and error:
            width = height = '—'
            note = error
        elif direct:
            from ..holography.direct_plan import training_shape
            height, width = training_shape(config)
            source = {'full':'目标原图', 'center':'中心 ROI', 'configured':'光路设置的相位范围'}[config.image_region]
            note = f'本次训练范围：{width}×{height} px · 来源：{source}'
        else:
            if config.native_image:
                source = '目标原图'
                if config.image_region == 'center':
                    source += f'（仅优化中心 ROI {config.direct_roi_width}×{config.direct_roi_height} px）'
            extent_x, extent_y = config.output_extent()
            note = (f'本次目标计算：{width}×{height} px · 来源：{source} · '
                    f'目标采样：{extent_x/width:.4g}×{extent_y/height:.4g} μm')
        for field, label, value in zip((u.output_width,u.output_height),self.task_dimensions,(width,height)):
            field.setVisible(not automatic)
            label.setVisible(automatic)
            label.setText(str(value))
        u.matchTargetButton.setVisible(not automatic)
        u.targetSamplingLabel.setText(note)

    def update_target(self):
        u = self.ui
        config = None
        try:
            config = u.values().resolve_target_size()
            if not config.target and (config.operation=='direct' or config.target_kind=='file'):
                self.show_sampling(config, '等待选择全息目标图像')
                u.inputImageSizeDisplay.clear()
                u.pixmaps.pop('input',None)
                u.pixmaps.pop('adapted',None)
                u.refresh_previews()
                return
            file_target = config.operation == 'direct' or config.target_kind == 'file'
            if file_target:
                config = image_job(config)
                with Image.open(config.target) as image:
                    width, height = image.size
                    note = f'{width} × {height} px'
                    image.thumbnail((1200,1200))
                    pix = self.pixmap(np.asarray(image.convert('L')))
                if (config.native_image or config.operation == 'direct') and config.image_region == 'center':
                    rw, rh = config.direct_roi_width, config.direct_roi_height
                    note += f' · 中心 ROI {rw} × {rh} px'
                    painter = QtGui.QPainter(pix)
                    painter.setPen(QtGui.QPen(QtGui.QColor('#00df92'), 2))
                    painter.drawRect(QtCore.QRectF((width-rw)//2*pix.width()/width, (height-rh)//2*pix.height()/height,
                                                   rw*pix.width()/width, rh*pix.height()/height))
                    painter.end()
                elif config.image_region == 'configured' and config.operation in ('generate','feedback') and not config.seed_result:
                    note += f' · 光路输出 {config.output_width} × {config.output_height} px'
                elif config.operation == 'generate' and config.native_image:
                    note += ' · 相位按原图尺寸输出'
                u.inputImageSizeDisplay.setText(note)
                u.pixmaps['input'] = pix
            self.show_sampling(config)
            if config.operation == 'direct' or (config.operation == 'feedback' and config.seed_result):
                from ..holography.direct_plan import direct_target,training_shape
                from ..holography.target_registration import seed_record,seed_sampling,feedback_target
                if config.mode == 'dual':
                    raise ValueError('Direct-SGD 需要单片 SLM')
                if config.operation == 'direct':
                    adapted = direct_target(config.target,config)
                else:
                    source,data = seed_record(config.seed_result)
                    border,pitch = seed_sampling(config,source,data)
                    adapted,_ = feedback_target(config,direct_target(config.target,source)**2,
                                               training_shape(source),border,pitch)
                    u.inputImageSizeDisplay.setText(note + ' · 评分范围沿用起始结果')
                u.pixmaps['adapted'] = self.pixmap(adapted*255)
                u.refresh_previews()
                return
            preview_config = config
            if not config.native_image:
                scale=min(1.,1200/max(config.output_width,config.output_height))
                preview_config=replace(config,output_width=max(1,round(config.output_width*scale)),
                                       output_height=max(1,round(config.output_height*scale)))
            if not file_target:
                u.inputImageSizeDisplay.setText(f'内置目标：{config.output_width} × {config.output_height} px')
                u.pixmaps['input']=self.pixmap(prepare_target(preview_config)*255)
            u.pixmaps['adapted'] = self.pixmap(prepare_target(preview_config)*255)
        except (OSError,ValueError,ZeroDivisionError,TypeError,KeyError) as exc:
            message = str(exc) if isinstance(exc,ValueError) else '未读取到有效图像'
            if config is not None:
                self.show_sampling(config, message)
            u.inputImageSizeDisplay.setText(message)
            u.pixmaps.pop('input',None)
            u.pixmaps.pop('adapted',None)
        u.refresh_previews()

    def select_camera_view(self, checked):
        self.ui.cameraDesignViewComboBox.setCurrentIndex(2 if checked else 1)

    def update_camera(self, *_):
        u = self.ui
        detail = getattr(u.controller.window, 'ccd_detail', None)
        if detail is not None:
            detail.geometry_overlay.sync(self)
        try:
            if self.raw_path is None:
                return
            u.pixmaps.pop('raw',None)
            raw = np.load(self.raw_path, mmap_mode='r',allow_pickle=False)
            config, profile, _ = self.preview_mapping()
            from ..holography.acquisition import sync_levels
            sync_levels(config, {}, raw)
            if profile:
                # A failed profile may be visualised, but never used for rectification.
                matrix = np.asarray(profile['matrix'])
                if profile.get('kind')=='slm_pattern_geometry' and not profile.get('target_plane_assumption'):
                    width,height=profile['panel_size_um']
                    config=replace(config,target_width_um=width,target_height_um=height)
                info = roi_info(matrix,config,raw.shape)
            else:
                info = roi_info(observation_matrix(config),config,raw.shape)
            signal = raw[...,1] if raw.ndim==3 else raw
            stride = max(1,int(np.ceil(max(signal.shape)/1200)))
            pixmap = self.pixmap(signal[::stride,::stride]/max(config.camera_white,1)*255).toImage().convertToFormat(QtGui.QImage.Format_RGB32)
            notes = []
            if u.showTargetRoiCheckBox.isChecked():
                overlays=[(info['quad'],'#ff3030',QtCore.Qt.SolidLine)]
                if profile:
                    from ..holography.target_registration import training_quad
                    try:
                        score = training_quad(profile,config,notes=notes)
                    except (ValueError,OSError,KeyError,TypeError) as exc:
                        notes.append(str(exc))
                        score = None
                    if score is not None:
                        overlays.append((score,'#00cc88',QtCore.Qt.DashLine))
                if config.show_observation_fov:
                    try:
                        outer=roi_info(matrix if profile else observation_matrix(config),replace(config,
                            target_width_um=config.target_width_um*config.observation_fov_scale,
                            target_height_um=config.target_height_um*config.observation_fov_scale),raw.shape)
                    except ValueError:
                        # A perspective map may be valid over the target while
                        # crossing infinity in the larger, optional overlay.
                        pass
                    else:
                        overlays.append((outer['quad'],'#ffb020',QtCore.Qt.DashLine))
                if profile and profile.get('measured_hull_um'):
                    hull=project(matrix,profile['measured_hull_um'])
                    overlays.append((hull,'#00bfff',QtCore.Qt.DashLine))
                if profile and profile.get('probe_size_um'):
                    width,height=profile['probe_size_um']
                    probe=roi_info(matrix,replace(config,target_width_um=width,target_height_um=height),raw.shape)
                    overlays.append((probe['quad'],'#00bfff',QtCore.Qt.DashLine))
                painter = QtGui.QPainter(pixmap)
                try:
                    painter.setRenderHint(QtGui.QPainter.Antialiasing)
                    for polygon,color,style in overlays:
                        painter.setPen(QtGui.QPen(QtGui.QColor(color),2,style))
                        painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x/stride,y/stride) for x,y in polygon]))
                    if profile and profile.get('validated') and list(raw.shape[:2])==profile.get('raw_shape'):
                        from .ccd_geometry_overlay import calibration_axes
                        from .ccd_detail_view import draw_calibration_axes
                        painter.scale(1/stride,1/stride)
                        draw_calibration_axes(painter,calibration_axes(matrix,config))
                finally:
                    painter.end()
            u.pixmaps['raw'] = QtGui.QPixmap.fromImage(pixmap)
            u.cameraPreview.setToolTip('红框为标定目标，绿框为训练或评分 ROI，橙框为外围视野，蓝框为标定探测范围。'+' · '.join(notes))
            if profile and profile.get('kind')=='slm_pattern_geometry':
                u.cameraPreview.setToolTip('红框：棋盘格推算的区域；橙色虚线：外围观察视野；蓝色虚线：实测角点范围。用于回环时采用目标平面 1:1 假设。')
            if u.cameraDesignViewComboBox.currentIndex()==2:
                candidate = replace(config,geometry_profile=profile) if profile else config
                if profile:
                    validate_profile(profile,candidate,hardware=self.current_hardware(),raw_shape=raw.shape)
                corrected = rectify(raw,candidate)
                u.pixmaps['rectified'] = self.pixmap(corrected/config.camera_white*255)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            u.pixmaps.pop('rectified',None)
            u.cameraPreview.setToolTip(str(exc))
        u.refresh_previews()
