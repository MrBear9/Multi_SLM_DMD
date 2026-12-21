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
OPERATIONS = ('generate', 'feedback', 'calibrate', 'direct', 'alignment')
MODE_HINTS = (
    '使用 SLM1。请核对 SLM1 的有效区域、像素间距和到目标平面的距离。',
    '使用 SLM2。请核对 SLM2 的有效区域、像素间距和到目标平面的距离。',
    '光依次经过 SLM1 和 SLM2。请填写两片之间的距离，以及 SLM2 到目标平面的距离。',
)
OPERATION_HINTS = {
    'generate': '在电脑上计算目标图的相位。选好目标图、目标尺寸和传播距离后点「开始」，完成后可加载相位查看实拍。',
    'feedback': '用 CCD 实拍结果改进当前目标图的相位。连接所选 SLM 和相机，核对目标 ROI，固定照明和曝光，再点「开始」。',
    'calibrate': '用多组测试相位和 CCD 实拍图拟合传播模型，供后续生成或回环复用。先核对映射和曝光，设置采集组数与训练轮数，再点「开始」。',
    'direct': '用单片 SLM 离线生成相位或批量比较参数。选择 SLM1 或 SLM2，在 Direct-SGD 页选目标图，设置距离、采样间距和 P、K，再点「开始」。',
    'alignment': '连接显示器输出型 DMD、双 SLM 和 CCD，固定曝光与增益后点「开始」。程序先逐片扫描照明，再从粗移位置测所选精修点阵。核对粗移、精修和复拍残差后点「确认并应用双 SLM 补偿」。',
}
VIEW_FIELDS = ('targetDesignViewComboBox', 'cameraDesignViewComboBox',
               'showTargetRoiCheckBox', 'rectifyTargetCheckBox')


class HolographyWindow(ExperimentWindow):
    def __init__(self, controller):
        super().__init__(controller.window)
        uic.loadUi(str(TOOLS_ROOT/'ui'/'HolographyWindow.ui'), self)
        for group in (self.propagationPathGroup, self.slmParametersGroup,
                      self.samplingParametersGroup, self.trainingParametersGroup):
            index = self.opticsPageLayout.indexOf(group)
            self.opticsPageLayout.removeWidget(group)
            section = ConfigurationSection(group)
            self.opticsPageLayout.insertWidget(index, section)
            section.toggle.setChecked(group in (self.propagationPathGroup, self.slmParametersGroup))
        self.contentLogSplitter.setStretchFactor(0, 1)
        self.contentLogSplitter.setStretchFactor(1, 0)
        self.contentLogSplitter.setCollapsible(0, False)
        self.log_width = 280
        self.contentLogSplitter.setSizes([1100, self.log_width])
        self.logSectionToggle.toggled.connect(self.set_log_expanded)
        self.contentLogSplitter.splitterMoved.connect(self.sync_log_toggle)
        self.parameter_height_with_preview = self.parameterScroll.maximumHeight()
        self.previewSectionToggle.toggled.connect(self.set_preview_expanded)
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
        self.outputPath.setText(self.preferences.value('output', str(Path.cwd()/'output'/'holography')))
        self.log.setMaximumBlockCount(500)
        self.last_guidance = (None, None)
        self.pixmaps = {}
        self.seed = 17
        for name in ('pythonPath', 'workerPath', 'target', 'model_path', 'outputPath'):
            getattr(self, name+'Browse').clicked.connect(lambda _, key=name: self.browse(key))
        self.startButton.clicked.connect(lambda: self.guarded(controller.start))
        self.stopButton.clicked.connect(controller.cancel)
        self.applyButton.clicked.connect(lambda: self.guarded(controller.apply_result))
        self.applyAlignmentButton.clicked.connect(lambda: self.guarded(controller.apply_alignment))
        self.loadResultButton.clicked.connect(lambda: self.guarded(self.load_result))
        self.closeButton.clicked.connect(self.close)
        self.loadConfigButton.clicked.connect(lambda: self.guarded(self.load_config))
        self.saveConfigButton.clicked.connect(lambda: self.guarded(self.save_config))
        self.cameraCenterButton.clicked.connect(lambda: self.guarded(self.use_camera_center))
        self.matchControlsButton.clicked.connect(self.match_control_sizes)
        self.matchTargetButton.clicked.connect(lambda: self.guarded(self.match_target_ratio))
        self.mode.currentIndexChanged.connect(self.update_controls)
        self.operation.currentIndexChanged.connect(self.update_controls)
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
        self.source_note = ('入射照明为首片 SLM 有效区内的均匀参考；实物请固定 DMD/光源。'
                            '连接但未参与优化的另一片 SLM 将设为全黑，任务结束恢复。')
        self.descriptionLabel.setText(self.source_note)
        self.descriptionLabel.setWordWrap(True)
        from .holography_lut import HolographyLutPanel
        self.lut_panel = HolographyLutPanel(self)
        self.settings = HolographySettings(self)
        self.seedBrowse.clicked.connect(lambda: self.guarded(self.browse_seed))
        self.registerTargetButton.clicked.connect(lambda: self.guarded(lambda: controller.start('registration')))
        self.inspectRegistrationButton.clicked.connect(lambda: self.guarded(self.settings.inspect_registration))
        self.directBrowse.clicked.connect(lambda: self.browse('target'))
        self.target.textChanged.connect(self.directTargetPath.setText)
        self.directTargetPath.textChanged.connect(self.target.setText)
        self.operation.currentIndexChanged.connect(self.select_operation_page)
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
        self.applyPreviewExposureButton.clicked.connect(lambda: self.guarded(controller.apply_preview_exposure))
        self.readGeometryExposureButton.clicked.connect(lambda: self.guarded(lambda: self.read_exposure('geometry_exposure_us')))
        self.readReconstructionExposureButton.clicked.connect(lambda: self.guarded(lambda: self.read_exposure('reconstruction_exposure_us')))
        self.set_values(replace(HolographyConfig.defaults(),array_count=0))
        self._exposure_default = True
        self.geometry_auto_exposure.clicked.connect(self.keep_exposure_choice)
        self.camera_connected(controller.window.camera_parameters)
        self.layered_sampling.toggled.connect(self.update_grid_report)
        self.auto_grid_size.toggled.connect(self.update_grid_report)
        for name in ('grid_width','grid_height','grid_margin','grid_limit','sampling_um','slm1_sampling_um','slm2_sampling_um',
                     'slm1_width','slm1_height','slm1_pitch_um','slm2_width','slm2_height','slm2_pitch_um',
                     'target_width_um','target_height_um'):
            getattr(self,name).valueChanged.connect(self.update_grid_report)
        self.initialization.currentIndexChanged.connect(self.update_controls)
        self.feedback_auto_calibrate.toggled.connect(self.update_controls)
        self.feedback_online_model.toggled.connect(self.update_controls)
        self.update_controls()

    def keep_exposure_choice(self):
        self._exposure_default = False

    def camera_connected(self, parameters):
        if self._exposure_default:
            self.geometry_auto_exposure.setChecked(bool(parameters.get('exposure_range')))
        self.sync_camera_levels(parameters)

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
        return HolographyConfig(**values, seed=self.seed)

    def set_values(self, config):
        self.keep_exposure_choice()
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
        self.lut_panel.pending = None
        self.settings.pending = config.geometry_profile or None
        self.settings.changed()
        # Change signals can clear confirmation while restoring other controls.
        self.mapping_confirmed.setChecked(config.mapping_confirmed)
        self.update_controls()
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
            self.log.appendPlainText(f'【{self.operation.currentText()}】{OPERATION_HINTS[operation]}')
        self.last_guidance = mode, operation

    def match_control_sizes(self):
        for key in self.values().active_slms:
            for axis in ('width','height'):
                getattr(self,key+'_controls_'+axis).setValue(getattr(self,key+'_'+axis).value())

    def read_exposure(self, name):
        window=self.controller.window
        if not window.camera_ready or 'exposure' not in window.camera_parameters:
            raise ValueError('请先连接相机并等待曝光参数返回。')
        getattr(self,name).setValue(window.camera_parameters['exposure'])
        self.log.appendPlainText('已读取相机当前曝光；任务中将按所选阶段保持固定。')

    def match_target_ratio(self):
        config = self.values().resolve_target_size()
        height = int(config.output_width * config.target_height_um / config.target_width_um + .5)
        low, high = self.output_height.minimum(), self.output_height.maximum()
        if not low <= height <= high:
            raise ValueError(f'按目标比例计算的高度为 {height}，超出 {low}～{high}；请调整目标计算宽度后再匹配。')
        self.output_height.setValue(height)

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
                self.log.appendPlainText('请在「目标与尺寸」选择该次训练使用的原图。')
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
            self.controller.result_path = Path(path)
            self.controller.validate_result()
            self.log.appendPlainText('已载入：'+path)
            self.update_controls()

    def select_operation_page(self, *_):
        self.pixmaps.pop('simulation', None)
        self.pixmaps.pop('target', None)
        if self.operation.currentIndex() == OPERATIONS.index('direct'):
            self.settingsTabs.setCurrentWidget(self.directPage)
        elif self.operation.currentIndex() == OPERATIONS.index('alignment'):
            self.mode.setCurrentIndex(2)
            self.settingsTabs.setCurrentWidget(self.alignmentPage)
        self.settings.preview_timer.start(0)

    def update_direct_summary(self, *_):
        if self.operation.currentIndex() != OPERATIONS.index('direct') or self.settings.loading:
            return
        from ..holography.direct_plan import effective_pitch, factors, phase_shape, sweep, training_shape
        self.direct_center_roi.setEnabled(self.direct_full_panel.isChecked())
        for field in (self.direct_roi_width,self.direct_roi_height):
            field.setEnabled(self.direct_full_panel.isChecked() and self.direct_center_roi.isChecked())
        for name in ('direct_start_um','direct_stop_um','direct_step_um'):
            getattr(self,name).setEnabled(self.direct_scan.isChecked())
        config = self.values()
        try:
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
        except ValueError as exc:
            self.directSummary.setText(str(exc))

    def update_controls(self, *_):
        running = self.controller.active
        direct = self.operation.currentIndex() == OPERATIONS.index('direct')
        aligning = self.operation.currentIndex() == OPERATIONS.index('alignment')
        # The same controls follow the task, so switching pages preserves ROI and exposure.
        parent = self.alignmentPage if aligning else self.geometryDesignPage
        if self.arrayPanel.parentWidget() is not parent:
            if aligning:
                self.alignmentGrid.addWidget(self.arrayPanel, 4, 0, 1, 4)
            else:
                self.geometryDesignPageLayout.insertWidget(1, self.arrayPanel)
            self.arrayPanel.show()
        full = CONTROLS['array_mode'][1].index('full')
        self.arrayModeComboBox.model().item(full).setEnabled(not aligning)
        if aligning and self.arrayModeComboBox.currentIndex() == full:
            self.arrayModeComboBox.setCurrentIndex(CONTROLS['array_mode'][1].index('split'))
            self.log.appendPlainText('完整对准需要试移余量，已从全幅联合优化切换为固定中心的分区优化。')
        self.settingsTabs.setTabVisible(self.settingsTabs.indexOf(self.alignmentPage),aligning)
        self.applyAlignmentButton.setEnabled(aligning and not running and self.controller.pending_alignment is not None)
        self.settingsTabs.setTabVisible(self.settingsTabs.indexOf(self.directPage),direct)
        for page in (self.targetDesignPage,self.cameraPage,self.geometryDesignPage,self.feedbackPage):
            visible = not direct and not (aligning and page in (self.geometryDesignPage,self.feedbackPage))
            self.settingsTabs.setTabVisible(self.settingsTabs.indexOf(page),visible)
        self.descriptionLabel.setText('单 SLM · 绿通道 sRGB 转振幅。按训练区域居中裁剪原图，不缩放。P、K 越大，所需显存越多。' if direct else self.source_note)
        self.designPreviewNotice.setVisible(not direct)
        if aligning:
            self.descriptionLabel.setText('以 DMD 中心为参考，测量两片 SLM 在当前 CCD 观察平面的横向补偿。')
            self.designPreviewNotice.setVisible(False)
        if direct:
            self.update_direct_summary()
        self.parameterContents.setEnabled(not running)
        for name in ('mode','operation','loadConfigButton','saveConfigButton','loadResultButton'):
            getattr(self, name).setEnabled(not running)
        self.startButton.setEnabled(not running and (not direct or self.mode.currentIndex()!=2))
        self.mode.setEnabled(not running and not aligning)
        self.stopButton.setEnabled(running)
        self.applyButton.setEnabled(not running and not aligning and self.controller.result_path is not None)
        if running:
            return
        active = ('slm1','slm2') if self.mode.currentIndex()==2 else (('slm1','slm2')[self.mode.currentIndex()],)
        for key in ('slm1','slm2'):
            for suffix in ('width','height','pitch_um'):
                getattr(self,key+'_'+suffix).setEnabled(key in active)
            for axis in ('width','height'):
                getattr(self,key+'_controls_'+axis).setEnabled(key in active and self.operation.currentIndex()!=2)
        self.matchControlsButton.setEnabled(self.operation.currentIndex()!=2)
        optimizing = self.operation.currentIndex()!=2
        self.initialization.setEnabled(optimizing)
        self.init_range_rad.setEnabled(optimizing)
        self.gs_iterations.setEnabled(optimizing and self.initialization.currentIndex()==1)
        self.update_grid_report()
        self.slm1_distance_mm.setEnabled(self.mode.currentIndex()==0)
        self.slm2_distance_mm.setEnabled(self.mode.currentIndex()!=0)
        self.inter_slm_mm.setEnabled(self.mode.currentIndex()==2)
        live = self.operation.currentIndex()!=0
        self.group1.setEnabled(live)
        self.mapping_confirmed.setEnabled(live)
        self.cameraCenterButton.setEnabled(live)
        for name in ('target','targetBrowse','steps','feedback_every'):
            getattr(self,name).setEnabled(self.operation.currentIndex()!=2)
        feedback=self.operation.currentIndex()==1
        fitting=self.operation.currentIndex()==2 or (feedback and (self.feedback_auto_calibrate.isChecked() or self.feedback_online_model.isChecked()))
        self.samples.setEnabled(fitting)
        self.epochs.setEnabled(self.operation.currentIndex()==2 or (feedback and self.feedback_auto_calibrate.isChecked()))
        self.feedback_every.setEnabled(False)
        for name in ('feedback_auto_calibrate','feedback_online_model','feedback_max_retries',
                     'feedback_lr_decay','feedback_min_lr','feedback_min_improvement',
                     'feedback_verify_repeats','feedback_patience'):
            getattr(self,name).setEnabled(feedback)
        for name in ('model_online_every','model_online_epochs','model_replay_size'):
            getattr(self,name).setEnabled(feedback and self.feedback_online_model.isChecked())
        self.model_learning_rate.setEnabled(fitting)
        self.model_validation_improvement.setEnabled(fitting)
        if hasattr(self,'settings'):
            self.settings.update_controls()

    def preview(self, kind, path):
        if kind == 'camera_raw':
            self.settings.raw_path = path
            self.settings.update_camera()
            return
        pixmap = QtGui.QPixmap(str(path))
        if not pixmap.isNull():
            self.pixmaps[kind] = pixmap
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

    def set_log_expanded(self, expanded):
        left, right = self.contentLogSplitter.sizes()
        if right:
            self.log_width = right
        width = self.log_width if expanded else 0
        self.contentLogSplitter.setSizes([max(1, left + right - width), width])
        self.sync_log_toggle()

    def sync_log_toggle(self, *_):
        width = self.contentLogSplitter.sizes()[1]
        if width:
            self.log_width = width
        with QtCore.QSignalBlocker(self.logSectionToggle):
            self.logSectionToggle.setChecked(bool(width))
        self.logSectionToggle.setArrowType(QtCore.Qt.RightArrow if width else QtCore.Qt.LeftArrow)

    def set_preview_expanded(self, expanded):
        self.previewSectionToggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.parameterScroll.setMaximumHeight(
            self.parameter_height_with_preview if expanded else QtWidgets.QWIDGETSIZE_MAX)
        self.previewSection.setVisible(expanded)
        if expanded:
            QtCore.QTimer.singleShot(0, self.refresh_previews)

    def refresh_previews(self, *_):
        if self.previewSection.isHidden():
            return
        target_key = ('target','input','adapted')[self.targetDesignViewComboBox.currentIndex()]
        if target_key=='target' and 'target' not in self.pixmaps:
            target_key='adapted'
        camera_key = ('camera','raw','rectified')[self.cameraDesignViewComboBox.currentIndex()]
        if camera_key=='camera' and 'camera' not in self.pixmaps:
            camera_key='raw'
        for name,key in (('target',target_key),('simulation','simulation'),('camera',camera_key)):
            label = getattr(self,name+'Preview')
            pixmap = self.pixmaps.get(key)
            if pixmap is None:
                label.setText('等待结果' if key!='rectified' else '暂无有效校正结果（查看悬停提示）')
                continue
            size=label.size()
            aspect=QtCore.Qt.KeepAspectRatio
            if key not in ('input','raw') and self.operation.currentIndex() != OPERATIONS.index('direct'):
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

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self,'pixmaps'):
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
