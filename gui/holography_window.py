"""Designer-editable child UI; intentionally has no training-runtime imports."""
from dataclasses import asdict, fields, replace
import json
import math
from pathlib import Path
import sys

from PyQt5 import QtCore, QtGui, QtWidgets, uic

from ..holography.config import HolographyConfig
from ..utils.paths import TOOLS_ROOT
from .configuration_sections import ConfigurationSection
from .experiment_window import ExperimentWindow
from .holography_settings import HolographySettings, CONTROLS, STORED_FIELDS

ENVIRONMENT_FIELDS = ('pythonPath', 'workerPath', 'outputPath')
OPERATIONS = ('generate','feedback','calibrate','direct','geometry','registration','lut','alignment')
SINGLE_TASKS = ('geometry','registration','direct','lut')
START_TEXT = dict(generate='开始生成',direct='开始生成',feedback='开始优化',calibrate='开始训练',
                  geometry='开始标定',registration='采集并定位',lut='开始扫描',alignment='开始对准')
TASK_NOTES = {
    'generate':'选择目标图，核对目标尺寸与传播距离。',
    'direct':'单片离线生成，按训练区域居中裁剪目标图。',
    'geometry':'核对目标区域和聚焦距离，通过验证后再应用映射。',
    'registration':'选择已有结果和对应原图，采集并定位目标。',
    'feedback':'核对几何映射并固定曝光，优化后复拍验证。',
    'alignment':'DMD 辅助成像 → 逐片聚焦标定 → 复拍验证',
    'calibrate':'核对几何映射、曝光与训练参数。',
    'lut':'请在第三页框选直线干涉条纹，然后读取 ROI。',
}
NAV_ICONS = {
    'generate':'M3 7l9-4 9 4-9 4z M3 12l9 4 9-4M3 17l9 4 9-4',
    'feedback':'M20 9a8 8 0 0 0-14-3l-3 3m0-5v5h5m-4 6a8 8 0 0 0 14 3l3-3m0 5v-5h-5',
    'geometry':'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6M8 12h8M12 8v8',
    'alignment':'M12 2v5M12 17v5M2 12h5M17 12h5M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0',
    'lut':'M3 3v18h18M6 17c10 0 2-12 14-12',
    'calibrate':'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10',
}
MODE_HINTS = (
    '使用 SLM1。请核对 SLM1 的有效区域、像素间距和到目标平面的距离。',
    '使用 SLM2。请核对 SLM2 的有效区域、像素间距和到目标平面的距离。',
    '光依次经过 SLM1 和 SLM2。请填写两片之间的距离，以及 SLM2 到目标平面的距离。',
)
VIEW_FIELDS = ('targetDesignViewComboBox', 'cameraDesignViewComboBox',
               'showTargetRoiCheckBox', 'rectifyTargetCheckBox')


class HolographyWindow(ExperimentWindow):
    def __init__(self, controller):
        super().__init__(controller.window)
        uic.loadUi(str(TOOLS_ROOT/'ui'/'HolographyWindow.ui'), self)
        self.resize(self.size().boundedTo(controller.window.size()))
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, True)
        self.help_dialog = None
        self.help_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence('F1'), self)
        self.help_shortcut.activated.connect(self.show_help)
        self.controller = controller
        self.preferences = QtCore.QSettings('Qing', 'Holography')
        self.pythonPath.setText(self.preferences.value('python', '' if getattr(sys, 'frozen', False) else sys.executable))
        self.bundled_worker = TOOLS_ROOT/'holography'/'worker.py'
        saved_worker = self.preferences.value('worker', '', type=str)
        self.workerPath.setText(saved_worker if saved_worker and Path(saved_worker).is_file()
                                else str(self.bundled_worker))
        main_output = controller.window.outputDirectoryEdit
        self.main_output = main_output.text()
        self.outputPath.setText(self.main_output)
        main_output.textChanged.connect(self.sync_main_output)
        self.log.setMaximumBlockCount(500)
        self.last_guidance = (None, None)
        self.pixmaps = {}
        self.seed = 17
        for name in ('pythonPath', 'workerPath', 'target', 'model_path', 'outputPath'):
            getattr(self, name+'Browse').clicked.connect(lambda _, key=name: self.browse(key))
        self.cameraCenterButton.clicked.connect(lambda: self.guarded(self.use_camera_center))
        self.matchControlsButton.clicked.connect(self.match_control_sizes)
        self.matchTargetButton.clicked.connect(lambda: self.guarded(self.match_target_ratio))
        for name in ('camera_pitch_um','camera_center_x','camera_center_y','camera_angle_deg',
                     'camera_dark','camera_white'):
            getattr(self,name).valueChanged.connect(lambda _: self.mapping_confirmed.setChecked(False))
        for name in ('camera_flip_x','camera_flip_y'):
            getattr(self,name).toggled.connect(lambda _: self.mapping_confirmed.setChecked(False))
        self.mapping_confirmed.setToolTip('原始相机坐标：X 向右、Y 向下；先水平/垂直翻转，再按图像坐标旋转。有效采样应包含 Binning 和目标平面到传感器的倍率。此处不自动推断光路方向。')
        self.camera_white.setToolTip('255 和 65535 随采集位深自动切换。其他自定义白电平在有效范围内保留，例如未左移的 12 位可填 4095。')
        for name in ('grid_width', 'grid_height'):
            getattr(self, name).setToolTip('勾选自动计算时，宽高随倍率、采样间距和目标视野变化。取消勾选可手动填写，运行时会补足视野。')
        self.cameraCenterButton.setToolTip('只填入原始帧几何中心；不代表已完成几何标定，不自动勾选确认。')
        from .holography_lut import HolographyLutPanel
        self.lut_panel = HolographyLutPanel(self)
        self.settings = HolographySettings(self)
        self.settings.preview_timer.timeout.connect(self.update_direct_summary)
        self.seedBrowse.clicked.connect(lambda: self.guarded(self.browse_seed))
        self.inspectRegistrationButton.clicked.connect(lambda: self.guarded(self.settings.inspect_registration))
        self.setup_workspace()
        self.mode.currentIndexChanged.connect(self.log_selection)
        self.operation.currentIndexChanged.connect(self.log_selection)
        for name in ('direct_step_um','direct_padding','direct_supersampling','direct_kernel',
                     'slm1_pitch_um','slm2_pitch_um','slm1_width','slm1_height','slm2_width','slm2_height','wavelength_nm'):
            control = getattr(self,name)
            if isinstance(control, QtWidgets.QCheckBox):
                signal = control.toggled
            elif isinstance(control, QtWidgets.QLineEdit):
                signal = control.textChanged
            elif isinstance(control, QtWidgets.QComboBox):
                signal = control.currentIndexChanged
            else:
                signal = control.valueChanged
            signal.connect(self.update_direct_summary)
        self.useGeometrySearchRoiButton.clicked.connect(lambda: self.guarded(self.use_geometry_search_roi))
        self.clearGeometrySearchRoiButton.clicked.connect(self.clear_geometry_search_roi)
        self.fitGeometryRangeButton.clicked.connect(lambda: self.guarded(self.settings.fit_geometry_range))
        self.set_values(replace(HolographyConfig.defaults(),array_count=0))
        self._exposure_default = True
        self.geometry_auto_exposure.clicked.connect(self.keep_exposure_choice)
        self.geometry_auto_exposure.toggled.connect(self.geometry_exposure_targetLabel.setVisible)
        self.geometry_auto_exposure.toggled.connect(self.geometry_exposure_target.setVisible)
        self.camera_connected(controller.window.camera_parameters)
        self.layered_sampling.toggled.connect(self.update_grid_report)
        self.auto_grid_size.toggled.connect(self.update_grid_report)
        for name in ('grid_width','grid_height','grid_margin','grid_limit','sampling_um','slm1_sampling_um','slm2_sampling_um',
                     'slm1_width','slm1_height','slm1_pitch_um','slm2_width','slm2_height','slm2_pitch_um',
                     'target_width_um','target_height_um'):
            getattr(self,name).valueChanged.connect(self.update_grid_report)
        self.initialization.currentIndexChanged.connect(self.update_controls)
        self.arrayModeComboBox.currentIndexChanged.connect(self.update_array_optimization)
        self.feedback_auto_calibrate.toggled.connect(self.update_controls)
        self.feedback_online_model.toggled.connect(self.update_controls)
        self.update_controls()

    @property
    def task(self):
        return OPERATIONS[self.operation.currentIndex()]

    def setup_workspace(self):
        self.task_buttons = QtWidgets.QButtonGroup(self)
        for key, icon in NAV_ICONS.items():
            button = getattr(self, key+'Nav')
            self.task_buttons.addButton(button)
            pix = QtGui.QPixmap()
            pix.loadFromData(('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" '
                'viewBox="0 0 24 24"><path stroke="#42649b" stroke-width="1.7" stroke-linecap="round" '
                f'stroke-linejoin="round" fill="none" d="{icon}"/></svg>').encode())
            button.setIcon(QtGui.QIcon(pix))
            button.setIconSize(QtCore.QSize(20,20))
            button.clicked.connect(lambda _, k=key: self.navigate(k))
        self.generationMethod.currentIndexChanged.connect(lambda: self.navigate('generate'))
        self.geometryType.currentIndexChanged.connect(lambda: self.navigate('geometry'))
        self.last_single = 0
        self.return_mode = None
        self.last_generation = None
        self.operation.currentIndexChanged.connect(self.select_operation_page)
        self.mode.currentIndexChanged.connect(self.update_controls)
        self.opticsButton.toggled.connect(self.show_settings)
        self.settingsTabs.currentChanged.connect(self.refresh_mapping_page)
        self.backButton.clicked.connect(self.opticsButton.click)
        self.helpButton.clicked.connect(self.show_help)
        self.logSectionToggle.toggled.connect(self.log.setVisible)
        self.log.hide()
        self.log.setFixedHeight(145)
        self.progress.setFixedWidth(148)
        self.statusText.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
        # Let the window shrink past the full navigation's minimum width.
        self.body.setMinimumWidth(880)
        self.taskHint.setWordWrap(True)
        self.parameterScroll.setFixedWidth(438)
        self.navigation.setFixedWidth(182)
        self.parameterLayout.setStretch(self.parameterLayout.count()-1,1)
        self.lutCurveLabel.setFixedHeight(156)
        self.lutCurveLabel.setMinimumWidth(0)
        self.previewTabs.currentChanged.connect(lambda: QtCore.QTimer.singleShot(0,self.refresh_previews))
        self.logSectionToggle.toggled.connect(lambda: QtCore.QTimer.singleShot(0,self.refresh_previews))
        for label in (self.cameraPreview,self.targetPreview,self.simulationPreview,self.lutCurveLabel,
                      self.cameraCompare,self.targetCompare,self.simulationCompare):
            label.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Ignored)
        for button in self.findChildren(QtWidgets.QPushButton):
            button.setAutoDefault(False)
        for group in (self.trainingParametersGroup,self.feedbackGroup,self.modelGroup,
                      self.geometryWorkflowGroup,self.geometryResultGroup,self.directAdvanced,
                      self.alignmentSettings,self.lut_panel.page.lutAdvanced,self.manualMappingGroup):
            layout = group.parentWidget().layout()
            index = layout.indexOf(group)
            layout.removeWidget(group)
            layout.insertWidget(index, ConfigurationSection(group))
        menu = QtWidgets.QMenu(self.fileMenu)
        self.fileMenu.setMenu(menu)
        for action, func in (
                (self.loadConfigButton,self.load_config),(self.saveConfigButton,self.save_config),
                (self.pathsAction,self.show_paths),(None,None),(self.loadResultButton,self.load_result),
                (self.geometryLoadButton,self.settings.load_profile),(self.geometrySaveButton,self.settings.save_profile),
                (None,None),(self.lutLoadButton,self.lut_panel.load),(self.lutSaveButton,self.lut_panel.save),
                (self.lutConvertButton,self.lut_panel.convert)):
            if action is None:
                menu.addSeparator()
            else:
                action.triggered.connect(lambda _, f=func:self.guarded(f))
                menu.addAction(action)
        self.startButton.clicked.connect(self.start_selected)
        self.repeatButton.clicked.connect(self.start_selected)
        self.stopButton.clicked.connect(self.controller.cancel)
        self.applyButton.clicked.connect(lambda:self.guarded(self.apply_phase))
        self.applyAlignmentButton.clicked.connect(lambda:self.guarded(self.controller.apply_alignment))
        self.taskHint.setToolTip('目标平面物理尺寸 · 波长。可在「光路设置」中修改。')

    def show_paths(self):
        self.opticsButton.setChecked(True)
        self.settingsTabs.setCurrentWidget(self.filesPage)

    def show_settings(self, enabled):
        self.body.setCurrentIndex(int(enabled))
        self.opticsButton.setVisible(not enabled)
        self.update_actions()
        if enabled:
            self.refresh_mapping_page()
        else:
            QtCore.QTimer.singleShot(0,self.refresh_previews)

    def refresh_mapping_page(self, *_):
        if self.settingsTabs.currentWidget() is self.mappingPage:
            self.settings.update_profile_status()
            self.settings.update_controls()

    def navigate(self, key):
        if key=='generate' and self.generationMethod.currentIndex():
            key='direct'
        if key=='geometry' and self.geometryType.currentIndex():
            key='registration'
        self.select_task(key)

    def select_task(self, key):
        self.operation.setCurrentIndex(OPERATIONS.index(key))
        self.opticsButton.setChecked(False)

    def start_selected(self):
        if self.task=='geometry':
            self.geometryStartButton.click()
        else:
            operation = self.task if self.task in ('registration','lut') else None
            self.guarded(lambda:self.controller.start(operation))

    def apply_phase(self):
        self.controller.apply_result()
        self.last_generation = None
        self.update_actions()
        self.message('已应用','相位已导入主界面。')

    def keep_exposure_choice(self):
        self._exposure_default = False

    def camera_connected(self, parameters):
        if self._exposure_default:
            self.geometry_auto_exposure.setChecked(bool(parameters.get('exposure_range')))
        self.sync_camera_levels(parameters)
        self.refresh_mapping_page()

    def sync_camera_levels(self, parameters, raw=None):
        from ..holography.acquisition import camera_levels
        dark, white = camera_levels(self.camera_dark.value(), self.camera_white.value(), parameters, raw)
        if white != self.camera_white.value():
            # A range change does not move the camera or invalidate the geometry.
            with QtCore.QSignalBlocker(self.camera_white), QtCore.QSignalBlocker(self.camera_dark):
                self.camera_white.setValue(white)
                self.camera_dark.setValue(dark)
            self.log.appendPlainText(f'按相机有效位深更新黑白电平为 {dark:g}～{white:g}。')

    def use_geometry_search_roi(self):
        from ..holography.spot_detection import search_rect
        detail=self.controller.window.ccd_detail
        if detail.displayed is None or detail.view.roi is None:
            raise ValueError('请先在第三页 CCD 细节预览中框选搜索区域，再返回读取；区域需包含全部定位点。')
        r=detail.view.roi
        document=detail._document(dict(name='几何定位搜索',x=r.x(),y=r.y(),width=r.width(),height=r.height()))
        document=json.loads(json.dumps(document,ensure_ascii=False))
        search_rect(document,detail.displayed[0].shape,self.controller.hardware_signature())
        self.settings.search_roi=document
        self.settings.changed()

    def clear_geometry_search_roi(self):
        self.settings.search_roi={}
        self.settings.changed()

    def update_grid_report(self, *_):
        if not hasattr(self, 'settings') or self.settings.loading:
            return
        try:
            config = self.values().resolve_target_size()
            layered = config.uses_layer_grids
            self.layered_sampling.setVisible(config.mode == 'dual')
            for slm in ('slm1', 'slm2'):
                control = getattr(self, slm+'_sampling_um')
                control.setSpecialValueText(f"随硬件（{getattr(config, slm+'_pitch_um'):g} μm）")
                control.setVisible(layered)
                getattr(self, slm+'_sampling_umLabel').setVisible(layered)
            self.sampling_um.setVisible(not layered)
            self.sampling_umLabel.setVisible(not layered)
            for name in ('slm2GridWidth', 'slm2GridHeight'):
                getattr(self, name).setVisible(layered)
                getattr(self, name+'Label').setVisible(layered)
            for axis, label in (('width','宽度'), ('height','高度')):
                getattr(self, f'grid_{axis}Label').setText(
                    ('SLM1 网格' if layered else 'ASM 网格') + label + ' / px')
            report = config.grid_report()
            w, h = report['width'], report['height']
            for control, size in ((self.grid_width, w), (self.grid_height, h)):
                with QtCore.QSignalBlocker(control):
                    control.setReadOnly(config.auto_grid_size)
                    control.setButtonSymbols(control.NoButtons if config.auto_grid_size else control.UpDownArrows)
                    control.setMaximum(max(16384, size) if config.auto_grid_size else 16384)
                    if config.auto_grid_size:
                        control.setValue(size)
            if layered:
                height2, width2 = report['shapes']['slm2']
                self.slm2GridWidth.setText(str(width2))
                self.slm2GridHeight.setText(str(height2))
            status = '；超过所设上限，无法开始' if not report['fits'] else ''
            description = (config.describe_grids(report) if layered else f'预计网格 {w}×{h}；FFT {2*w}×{2*h}')
            self.gridResourceLabel.setText(
                f'{description}；最大单个 FFT 复数数组约 '
                f"{report['fft_array_mib']:.0f} MiB（训练总占用更高，未检测显存）{status}")
        except ValueError as exc:
            self.gridResourceLabel.setText(str(exc))

    def event(self, event):
        if event.type() == QtCore.QEvent.EnterWhatsThisMode:
            QtWidgets.QWhatsThis.leaveWhatsThisMode()
            QtCore.QTimer.singleShot(0, self.show_help)
            return True
        return super().event(event)

    def show_help(self):
        if self.help_dialog is None:
            from .holography_help import HolographyHelp
            self.help_dialog = HolographyHelp(self)
        self.help_dialog.show()
        self.help_dialog.raise_()
        self.help_dialog.activateWindow()

    def guarded(self, action):
        try:
            action()
        except Exception as exc:
            self.log.appendPlainText(str(exc))
            QtWidgets.QMessageBox.warning(self, '全息操作未完成', str(exc))

    def values(self):
        values = {}
        for field in fields(HolographyConfig):
            if field.name in ('seed','geometry_profile') or field.name in CONTROLS or field.name in STORED_FIELDS:
                continue
            control = getattr(self, field.name)
            if isinstance(control, QtWidgets.QCheckBox):
                value = control.isChecked()
            elif isinstance(control, QtWidgets.QLineEdit):
                value = control.text().strip()
            elif isinstance(control, QtWidgets.QComboBox):
                value = (('slm1','slm2','dual') if field.name == 'mode' else OPERATIONS)[control.currentIndex()]
            else:
                value = control.value()
            values[field.name] = value
        values.update(self.settings.values())
        if values['operation'] == 'alignment':
            values.update(array_count=0,array_focus_scan=True)
        if values['operation'] == 'direct' and values['image_region'] == 'configured' and not self.settings.legacy_direct_scope:
            values['direct_full_panel'] = False
        if values['mode']=='dual' and values['operation']=='feedback':
            # A single-panel seed is not an input to this job. Keep the editor intact.
            values.update(seed_result='',score_border_px=0)
        return HolographyConfig(**values, seed=self.seed)

    def sync_input_sizes(self, owner=None):
        """Use the imported source, never the temporary test, rotated bitmap or panel canvas."""
        w = self.controller.window
        changed = False
        for key in (owner,) if owner else w.paths:
            size = w.inputs.source_sizes.get(key) if w.paths[key] else None
            if size and w.demo_directory and Path(w.paths[key][0]).is_relative_to(w.demo_directory.name):
                size = None
            controls = ((self.referenceWidthSpinBox,self.referenceHeightSpinBox) if key == 'dmd'
                        else (getattr(self,key+'_width'),getattr(self,key+'_height')))
            if size is None:
                prefix = 'reference' if key == 'dmd' else key
                size = tuple(getattr(HolographyConfig,prefix+'_'+axis) for axis in ('width','height'))
            if not all(box.minimum() <= value <= box.maximum() for box,value in zip(controls,size)):
                self.log.appendPlainText(f'{key.upper()} 输入尺寸超出光路参数范围，保留原设置。')
                continue
            for axis,box,value in zip(('width','height'),controls,size):
                if box.value() == value:
                    continue
                if key != 'dmd':
                    points = getattr(self,key+'_controls_'+axis)
                    if points.value() == box.value():
                        with QtCore.QSignalBlocker(points):
                            points.setValue(value)
                with QtCore.QSignalBlocker(box):
                    box.setValue(value)
                changed = True
        if changed:
            self.settings.changed()
            self.update_direct_summary()
            w.ccd_detail.geometry_overlay.input_changed(self.values())

    def set_values(self, config):
        self.keep_exposure_choice()
        self.return_mode = None
        self.settings.loading = True
        for key, value in asdict(config).items():
            if key in CONTROLS or key in STORED_FIELDS or key in ('geometry_profile','seed'):
                continue
            control = getattr(self, key, None)
            if isinstance(control, QtWidgets.QCheckBox):
                control.setChecked(value)
            elif isinstance(control, QtWidgets.QLineEdit):
                control.setText(value)
            elif isinstance(control, QtWidgets.QComboBox):
                control.setCurrentIndex((('slm1','slm2','dual') if key == 'mode' else OPERATIONS).index(value))
            elif control is not None:
                control.setValue(value)
        self.seed = config.seed
        self.settings.set_values(config)
        if self.mode.currentIndex()!=2:
            self.last_single = self.mode.currentIndex()
        self.lut_panel.pending = None
        self.settings.pending = self.settings.profile or None
        self.last_generation = None
        self.settings.changed()
        # Change signals can clear confirmation while restoring other controls.
        self.mapping_confirmed.setChecked(config.mapping_confirmed)
        self.select_operation_page()
        self.log_selection()

    def log_selection(self, *_):
        if self.settings.loading:
            return
        mode = self.mode.currentIndex()
        operation = OPERATIONS[self.operation.currentIndex()]
        old_mode, old_operation = self.last_guidance
        if mode != old_mode:
            self.log.appendPlainText(f'【{self.mode.currentText()}】{MODE_HINTS[mode]}')
        if operation != old_operation:
            self.log.appendPlainText(f'【{self.operation.currentText()}】{TASK_NOTES[operation]}')
        self.last_guidance = mode, operation

    def match_control_sizes(self):
        for key in self.values().active_slms:
            for axis in ('width','height'):
                getattr(self,key+'_controls_'+axis).setValue(getattr(self,key+'_'+axis).value())

    def match_target_ratio(self):
        config = self.values().resolve_target_size()
        height = int(config.output_width * config.target_height_um / config.target_width_um + .5)
        low, high = self.output_height.minimum(), self.output_height.maximum()
        if not low <= height <= high:
            raise ValueError(f'按目标比例计算的高度为 {height}，超出 {low}～{high}；请调整目标计算宽度后再匹配。')
        self.output_height.setValue(height)

    def sync_main_output(self, path):
        if self.outputPath.text() in ('',self.main_output):
            self.outputPath.setText(path)
        self.main_output = path

    def browse(self, name):
        field = getattr(self, name)
        if name == 'outputPath':
            path = QtWidgets.QFileDialog.getExistingDirectory(self, '结果目录', field.text())
        else:
            filters = {'target':'Images (*.png *.bmp *.tif *.tiff *.jpg *.jpeg)',
                       'model_path':'Model (model.json)', 'workerPath':'Python (*.py)',
                       'pythonPath':'Python (python.exe python);;All files (*)'}
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '选择文件', field.text(), filters[name])
        if path:
            field.setText(path)

    def browse_seed(self):
        from ..holography.target_registration import read_seed
        from ..holography.direct_plan import phase_shape
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self,'选择 Direct-SGD 单组结果',self.seed_result.text(),'Result (result.json)')
        if path:
            source = read_seed(path)
            self.seed_result.setText(path)
            self.target_kind.setCurrentIndex(0)
            if Path(source.target).is_file():
                self.target.setText(source.target)
            else:
                self.target.clear()
                self.log.appendPlainText('请在右侧选择该次训练使用的原图。')
            height, width = phase_shape(source)
            self.log.appendPlainText(f'起始相位：{source.mode.upper()} · {width}×{height} px · 离线距离 {source.direct_distance_mm:g} mm。请核对当前有效区和实际距离。')

    def use_camera_center(self):
        packet = self.controller.window.camera_preview_packet
        if packet is None:
            raise ValueError('请先连接相机并等待一帧。')
        # Packet metadata keeps raw sensor dimensions even when preview rotated.
        shape = packet[1].get('raw_shape', packet[0].shape)
        self.camera_center_x.setValue((shape[1]-1)/2)
        self.camera_center_y.setValue((shape[0]-1)/2)
        self.mapping_confirmed.setChecked(False)
        self.log.appendPlainText('已填相机中心；请核对映射方向、有效采样和实际目标位置。')

    def load_config(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '载入全息参数', '', 'JSON (*.json)')
        if path:
            data = json.loads(Path(path).read_text(encoding='utf-8'))
            config = HolographyConfig.from_dict(data.get('config', data))
            environment = data.get('environment', {}) if 'config' in data else {}
            view = data.get('view', {}) if 'config' in data else {}
            if not isinstance(environment, dict) or not isinstance(view, dict):
                raise ValueError('全息参数中的环境或预览设置格式不正确。')
            for key, value in environment.items():
                if key not in ENVIRONMENT_FIELDS or not isinstance(value, str):
                    raise ValueError('未知或无效的全息环境参数：'+key)
            for key, value in view.items():
                if key not in VIEW_FIELDS:
                    raise ValueError('未知全息预览参数：'+key)
                control = getattr(self, key)
                if isinstance(control, QtWidgets.QComboBox):
                    valid = isinstance(value, str) and control.findText(value) >= 0
                else:
                    valid = type(value) is bool
                if not valid:
                    raise ValueError('无效的全息预览参数：'+key)
            self.set_values(config)
            self.sync_input_sizes()
            self.sync_camera_levels(self.controller.window.camera_parameters)
            for key, value in environment.items():
                getattr(self, key).setText(value)
            # Restore together: the rectification checkbox normally changes the
            # camera preview combo, but a saved combo selection must win here.
            blockers = [QtCore.QSignalBlocker(getattr(self, key)) for key in VIEW_FIELDS]
            for key, value in view.items():
                control = getattr(self, key)
                if isinstance(control, QtWidgets.QComboBox):
                    control.setCurrentText(value)
                else:
                    control.setChecked(value)
            del blockers
            self.settings.update_camera()
            self.refresh_previews()
            self.mapping_confirmed.setChecked(False)
            self.log.appendPlainText(f'已载入全息参数：{path}\n尺寸设置：{self.targetSizingModeComboBox.currentText()}；'
                f'目标视野 {self.target_width_um.value():g} × {self.target_height_um.value():g} μm。')

    def save_config(self):
        # Commit typed spin-box text even if it has not lost focus yet.
        for control in self.findChildren(QtWidgets.QAbstractSpinBox):
            if control.window() is self:
                control.interpretText()
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '保存全息参数', 'holography.json', 'JSON (*.json)')
        if path:
            view = {}
            for key in VIEW_FIELDS:
                control = getattr(self, key)
                view[key] = control.currentText() if isinstance(control, QtWidgets.QComboBox) else control.isChecked()
            document = {'kind':'holography_parameters', 'version':1,
                        'config':asdict(self.values()),
                        'environment':{key:getattr(self,key).text().strip() for key in ENVIRONMENT_FIELDS},
                        'view':view}
            Path(path).write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
            self.log.appendPlainText('已保存全息参数（含文件与环境、预览设置）：'+path)

    def load_result(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '载入生成的相位结果', '', 'Result (result.json)')
        if path:
            previous = self.controller.result_path
            self.controller.result_path = Path(path)
            try:
                paths = self.controller.validate_result()
            except Exception:
                self.controller.result_path = previous
                raise
            self.select_task('generate')
            self.mode.setCurrentIndex(2 if len(paths)>1 else int('slm2' in paths))
            self.last_generation = (self.task,self.mode.currentIndex())
            self.log.appendPlainText('已载入：'+path)
            self.update_controls()

    def select_operation_page(self, *_):
        task = self.task
        with QtCore.QSignalBlocker(self.generationMethod), QtCore.QSignalBlocker(self.geometryType):
            if task in ('generate','direct'):
                self.generationMethod.setCurrentIndex(int(task=='direct'))
            if task in ('geometry','registration'):
                self.geometryType.setCurrentIndex(int(task=='registration'))
        if self.settings.loading:
            return
        # A task-specific hardware restriction should not silently retarget a generated phase.
        if task=='alignment' or task in SINGLE_TASKS:
            if self.return_mode is None:
                self.return_mode = self.mode.currentIndex()
            self.mode.setCurrentIndex(2 if task=='alignment' else self.last_single)
        elif self.return_mode is not None:
            self.mode.setCurrentIndex(2 if self.return_mode==2 else self.last_single)
            self.return_mode = None
        self.update_metrics()
        self.pixmaps.pop('simulation',None)
        self.pixmaps.pop('target',None)
        self.update_controls()
        if not self.comparing or task not in ('generate','direct','feedback'):
            self.previewTabs.setCurrentWidget(self.curvePage if task=='lut' else
                self.targetPreviewGroup if task in ('generate','direct') else self.cameraPreviewGroup)
        self.parameterScroll.verticalScrollBar().setValue(0)
        self.settings.preview_timer.start(0)
        if task=='lut':
            self.lut_panel.refresh()

    def begin_task(self):
        self.last_generation = None
        self.message('运行中',START_TEXT[self.task])
        self.settings.raw_path = None
        for key in ('camera','raw','rectified','simulation','target'):
            self.pixmaps.pop(key,None)
        if self.task in ('geometry','registration'):
            self.settings.pending = None
            self.settings.registration_frame = None
            self.settings.update_profile_status()
        if self.task=='lut':
            self.lut_panel.pending = None
            self.lut_panel.refresh()
        if self.task in ('geometry','registration','alignment','lut','feedback','calibrate'):
            if not self.comparing:
                self.previewTabs.setCurrentWidget(self.cameraPreviewGroup)
            self.cameraDesignViewComboBox.setCurrentIndex(0 if self.task in ('feedback','calibrate') else 1)
        self.refresh_previews()

    def task_finished(self, success, cancelled):
        if not success:
            self.message('已停止' if cancelled else '未完成',
                         self.controller.worker_error or '任务已停止，请查看日志。')
            if not cancelled:
                self.logSectionToggle.setChecked(True)
            return
        if self.controller.result_path:
            self.last_generation = (self.task,self.mode.currentIndex())
        if self.task=='lut':
            self.previewTabs.setCurrentWidget(self.curvePage)
        self.update_actions()
        if not self.repeatButton.isVisibleTo(self):
            self.message('完成','任务已完成，详见运行日志。')

    def message(self, state, text):
        self.stateLabel.setText(state)
        self.statusText.setToolTip(text)
        self.statusText.setText(self.statusText.fontMetrics().elidedText(
            text.replace('\n',' '),QtCore.Qt.ElideRight,max(80,self.statusText.width())))

    def update_actions(self):
        running, shared = self.controller.active,self.opticsButton.isChecked()
        task = self.task
        self.taskHint.setText(f'{self.target_width_um.value()/1000:g} × {self.target_height_um.value()/1000:g} mm   ·   {self.wavelength_nm.value():g} nm'
                              if task not in ('direct','lut') else f'{self.wavelength_nm.value():g} nm')
        self.backButton.setVisible(shared and not running)
        self.logSectionToggle.setVisible(not shared)
        self.progress.setVisible(running)
        self.stopButton.setVisible(running)
        self.stopButton.setEnabled(running)
        self.applyAlignmentButton.setEnabled(not running and task=='alignment' and self.controller.pending_alignment is not None)
        self.applyButton.setEnabled(not running and self.controller.result_path is not None and
                                    self.last_generation==(task,self.mode.currentIndex()))
        self.lutApplyButton.setEnabled(not running and bool(self.lut_panel.pending)
                                      and self.lut_panel.pending.get('slm')==('slm1','slm2','dual')[self.mode.currentIndex()])
        apply = None
        if task=='alignment':
            apply = self.applyAlignmentButton
        elif task in ('geometry','registration') and self.settings.pending is not self.settings.profile:
            apply = self.applyGeometryButton
        elif task=='lut':
            apply = self.lutApplyButton
        elif task in ('generate','feedback','direct'):
            apply = self.applyButton
        if running or shared or not apply or not apply.isEnabled():
            apply = None
        for b in (self.applyButton,self.applyAlignmentButton,self.applyGeometryButton,self.lutApplyButton):
            b.setVisible(b is apply)
        start = self.geometryStartButton if task=='geometry' else self.startButton
        self.startButton.setText(START_TEXT[task])
        self.startButton.setEnabled(not running and (task not in SINGLE_TASKS or self.mode.currentIndex()!=2))
        for b in (self.startButton,self.geometryStartButton):
            b.setVisible(not running and not shared and not apply and b is start)
        self.repeatButton.setVisible(bool(apply))
        self.repeatButton.setEnabled(start.isEnabled())
        if running:
            self.stateLabel.setText('运行中')
        elif shared:
            self.message('设置','与当前任务共用参数，修改后直接生效。')
        elif apply:
            self.message('待确认','请核对结果后应用。')
        else:
            self.message('就绪',TASK_NOTES.get(task,'') if start.isEnabled() else '请核对调制器与相机光路设置。')

    def update_direct_summary(self, *_):
        if self.task!='direct' or self.settings.loading:
            return
        from ..holography.direct_plan import effective_pitch, factors, phase_shape, sweep, training_shape
        for name in ('direct_start_um','direct_stop_um','direct_step_um'):
            getattr(self,name).setVisible(self.direct_scan.isChecked())
            getattr(self,name+'Label').setVisible(self.direct_scan.isChecked())
        config = self.values()
        try:
            if config.target:
                from ..holography.target import image_job
                config = image_job(config)
            total, _ = sweep(config)
            h,w = phase_shape(config)
            rh,rw = training_shape(config)
            if config.direct_scan and config.direct_start_um != config.direct_stop_um:
                physical = '物理宽高随间距变化'
            else:
                pitch = effective_pitch(config)
                physical = f'{rw*pitch/1000:g} × {rh*pitch/1000:g} mm · 采样 {pitch:g} μm'
            factor = max(factors(config.direct_padding,'P')) * max(factors(config.direct_supersampling,'K'))
            mib = h*w*factor**2*8/1024**2
            self.directSummary.setText(f'相位 {w}×{h} · ROI {rw}×{rh} · {physical} · {config.wavelength_nm:g} nm · 共 {total} 组\n'
                                       f'最大 FFT {w*factor}×{h*factor}，单个复数数组 {mib:.1f} MiB，训练需要多个数组。')
        except (OSError, ValueError) as exc:
            self.directSummary.setText(str(exc))

    def update_array_optimization(self, *_):
        # Move the actual controls, so changing tasks or loading a file needs no value copying.
        optimize = self.task in ('geometry','alignment') and self.arrayModeComboBox.currentIndex()!=0
        if optimize == (self.arrayOptimizationGrid.indexOf(self.steps)>=0):
            return
        for row,(field,home,index) in enumerate(((self.steps,self.trainingFormLayout,0),
                                               (self.learning_rate,self.trainingParametersGroupLayout,3))):
            layout = self.arrayOptimizationGrid if optimize else home
            label = getattr(self,field.objectName()+'Label')
            for column,widget in enumerate((label,field)):
                layout.addWidget(widget,row if optimize else index,column)
                widget.show()

    def update_controls(self, *_):
        if self.settings.loading:
            return
        task, mode = self.task, self.mode.currentIndex()
        if mode!=2:
            self.last_single = mode
        running = self.controller.active
        aligning, direct = task=='alignment', task=='direct'
        feedback, calibrate = task=='feedback', task=='calibrate'
        geo = task in ('geometry','registration')
        generation = direct or task=='generate'
        fitting = calibrate or (feedback and (self.feedback_auto_calibrate.isChecked() or self.feedback_online_model.isChecked()))
        button = getattr(self,('generate' if generation else 'geometry' if geo else task)+'Nav')
        button.setChecked(True)
        self.taskTitle.setText(button.text())
        self.mode.model().item(2).setEnabled(task not in SINGLE_TASKS)
        self.mode.setEnabled(not aligning)
        parent = self.alignmentPage if aligning else self.geometryDesignPage
        if self.arrayPanel.parentWidget() is not parent:
            parent.layout().insertWidget(0,self.arrayPanel)
            self.arrayPanel.show()
        full = CONTROLS['array_mode'][1].index('full')
        self.alignmentArrayComboBox.setVisible(not aligning)
        self.array_focus_scan.setVisible(not aligning)
        self.arrayModeComboBox.model().item(full).setEnabled(not aligning)
        if aligning and self.arrayModeComboBox.currentIndex()==full:
            self.arrayModeComboBox.setCurrentIndex(CONTROLS['array_mode'][1].index('split'))
            self.log.appendPlainText('完整对准需要试移余量，已切换为固定中心的分区优化。')
        self.update_array_optimization()
        self.update_navigation()
        self.distanceForm.setVisible(not direct and task!='lut')
        self.imageForm.setVisible(generation or feedback or task=='registration')
        self.target_kindLabel.setVisible(not direct)
        self.target_kind.setVisible(not direct)
        self.registrationGroup.setVisible((feedback and mode!=2) or task=='registration')
        self.trainingForm.setVisible(feedback or calibrate or task=='generate')
        self.feedback_auto_calibrate.setVisible(feedback)
        self.feedback_online_model.setVisible(feedback)
        self.geometryDesignPage.setVisible(task=='geometry')
        self.geometry_exposure_target.setVisible(self.geometry_auto_exposure.isChecked())
        self.geometry_exposure_targetLabel.setVisible(self.geometry_auto_exposure.isChecked())
        self.geometryRangeNote.setVisible(task=='geometry')
        self.alignmentPage.setVisible(aligning)
        self.directPage.setVisible(direct)
        self.directSummary.setVisible(direct)
        self.lut_panel.page.setVisible(task=='lut')
        self.previewTabs.setTabVisible(self.previewTabs.indexOf(self.comparePage),generation or feedback)
        self.previewTabs.setTabVisible(self.previewTabs.indexOf(self.curvePage),task=='lut')
        self.mapping_confirmed.setVisible(feedback or calibrate)
        self.geometryStatusDisplay.setVisible(geo or feedback or calibrate)
        self.geometryErrorDisplay.setVisible(geo)
        self.alignmentSummary.setVisible(aligning)
        self.trainingParametersGroup.parentWidget().setVisible(task=='generate' or feedback)
        self.feedbackGroup.parentWidget().setVisible(feedback)
        self.modelGroup.parentWidget().setVisible(fitting)
        self.directAdvanced.parentWidget().setVisible(direct)
        self.geometryResultGroup.parentWidget().setVisible(geo or feedback or calibrate)
        for key,visible in (('slm1_distance_mm',mode==0),('slm2_distance_mm',mode!=0),
                            ('inter_slm_mm',mode==2),('steps',not calibrate),('samples',fitting),
                            ('epochs',calibrate or (feedback and self.feedback_auto_calibrate.isChecked()))):
            getattr(self,key).setVisible(visible)
            getattr(self,key+'Label').setVisible(visible)
        for w in (self.parameterContents,self.navigation,self.settingsTabs,self.fileMenu,self.opticsButton,self.operation):
            w.setEnabled(not running)
        if not running:
            for i,key in enumerate(('slm1','slm2')):
                for suffix in ('width','height','pitch_um','controls_width','controls_height'):
                    getattr(self,key+'_'+suffix).setEnabled(mode in (i,2) and (not calibrate or not suffix.startswith('controls')))
            self.matchControlsButton.setEnabled(not calibrate)
            self.gs_iterations.setEnabled(self.initialization.currentIndex()==1)
            for name in ('model_online_every','model_online_epochs','model_replay_size'):
                getattr(self,name).setEnabled(self.feedback_online_model.isChecked())
            self.update_grid_report()
            self.update_direct_summary()
        self.settings.update_controls()

    @property
    def comparing(self):
        return self.previewTabs.currentWidget() is self.comparePage

    def preview(self, kind, path):
        if kind == 'camera_raw':
            self.settings.raw_path = path
            self.settings.update_camera()
            return
        pixmap = QtGui.QPixmap(str(path))
        if not pixmap.isNull():
            self.pixmaps[kind] = pixmap
            if kind=='simulation' and self.task in ('generate','direct') and not self.comparing:
                self.previewTabs.setCurrentWidget(self.simulationPreviewGroup)
            self.refresh_previews()

    def update_metrics(self, message=None):
        fields={'camera_loss':('cameraLossLabel','实拍误差'),'best_loss':('bestLossLabel','最佳实拍'),
                'model_loss':('modelLossLabel','模型验证'),'simulation_loss':('simulationLossLabel','模拟误差')}
        for key,(name,label) in fields.items():
            if message is None:
                getattr(self,name).setText(label+'：—')
            elif key in message:
                value=float(message[key])
                if not math.isfinite(value):raise ValueError('误差记录包含非有限数值。')
                getattr(self,name).setText(f'{label}：{value:.6f}')
        self.metrics.setVisible(message is not None)
        for label in self.metrics.findChildren(QtWidgets.QLabel):
            label.setVisible(not label.text().endswith('—'))

    def refresh_previews(self, *_):
        if self.body.currentIndex()!=0:
            return
        target_key = ('target','input','adapted')[self.targetDesignViewComboBox.currentIndex()]
        if target_key=='target' and 'target' not in self.pixmaps:
            target_key='adapted'
        camera_key = ('camera','raw','rectified')[self.cameraDesignViewComboBox.currentIndex()]
        if camera_key=='camera' and 'camera' not in self.pixmaps:
            camera_key='raw'
        if self.comparing:
            self.targetCompareTitle.setText({'target':'训练目标','input':'输入原图','adapted':'适配后目标'}[target_key])
            self.cameraCompareTitle.setText({'camera':'实拍重建','raw':'CCD 原图','rectified':'校正结果'}[camera_key])
            self.cameraCompare.setToolTip(self.cameraPreview.toolTip())
        for name,key in (('target',target_key),('simulation','simulation'),('camera',camera_key)):
            label = getattr(self,name+('Compare' if self.comparing else 'Preview'))
            pixmap = self.pixmaps.get(key)
            if pixmap is None:
                label.setText('等待结果' if key!='rectified' else '暂无有效校正结果（查看悬停提示）')
                continue
            size=label.size()
            aspect=QtCore.Qt.KeepAspectRatio
            native = self.settings.uses_native_preview()
            if key not in ('input','raw') and self.task != 'direct' and not native:
                ratio=self.target_width_um.value()/max(self.target_height_um.value(),.001)
                width=min(size.width(),int(size.height()*ratio))
                size=QtCore.QSize(max(1,width),max(1,int(width/ratio)))
                aspect=QtCore.Qt.IgnoreAspectRatio
            label.setPixmap(pixmap.scaled(size,aspect,QtCore.Qt.SmoothTransformation))

    def showEvent(self, event):
        super().showEvent(event)
        if hasattr(self,'settings') and not self.controller.active:
            parameters=getattr(self.controller.window,'camera_parameters',{})
            if self.cameraProfileComboBox.currentIndex()==0 and not self.settings.profile and parameters.get('camera',{}).get('pixel_size_um'):
                self.settings.changed('camera_profile')

    def update_navigation(self):
        compact = self.width() < 1100
        self.navigation.setVisible(not compact)
        self.operation.setVisible(compact)
        self.operationLabel.setVisible(compact)
        for label,field,choices in ((self.generationLabel,self.generationMethod,('generate','direct')),
                                    (self.geometryTypeLabel,self.geometryType,('geometry','registration'))):
            show = not compact and self.task in choices
            label.setVisible(show)
            field.setVisible(show)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self,'task_buttons'):
            self.update_navigation()
            self.refresh_previews()

    def closeEvent(self, event):
        if self.controller.active:
            self.controller.cancel()
            self.log.appendPlainText('正在停止任务并恢复显示，请稍后关闭。')
            event.ignore()
        else:
            if self.help_dialog is not None:
                self.help_dialog.close()
            event.accept()
