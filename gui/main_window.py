"""MainWindow: configuration, previews, device lifecycle and sequence playback."""
from __future__ import annotations

from functools import partial
import ipaddress
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets, uic

from ..devices.zkwx_slm import sdk as zkwx
from ..devices.zkwx_slm.controller import select_monitor
from ..devices.magicholo_slm.controller import select_display
from ..devices.magicholo_slm import sdk as magic
from ..devices.dvp2_camera import sdk as dvp
from ..devices.dvp2_camera.controller import camera_identity
from ..utils.paths import TOOLS_ROOT
from ..utils.image_transforms import ImageTransform
from ..utils.panel_fill import PanelFill
from ..utils.dmd_images import DmdImageOptions, prepare_image
from .configuration import (PANEL_FIELDS, editors, read_values, apply_values, read_configuration,
                            write_configuration, input_path, pil_image_qimage,
                            camera_qimage, set_preview)
from .dmd_backends import DMD_BACKENDS, selected_dmd, create_display
from .device_task import DeviceTask
from .configuration_sections import setup_configuration_sections
from .camera_worker import CameraWorker, CaptureRequest
from .ccd_detail import CcdDetailController, acquisition_fps_text
from .ccd_detail_view import orientation_matrix
from .array_preview import draw_dots
from .toupcam_controls import ToupControls
from .live_inputs import LiveInputs
from .image_sequence import FrameError, frame_origin, indexed_paths
from .capture_export import CaptureExport
from .holography_controller import HolographyController
from ..utils.camera_settings import selected_camera, camera_value

DISPLAY_KEYS = ('dmd', 'slm1', 'slm2')
TRANSFORM_SUFFIXES = ('RotationSpinBox', 'HorizontalFlipCheckBox', 'VerticalFlipCheckBox')
CAMERA_CONTROLS = ('exposure', 'gain', 'auto')


def windows_display_order(settings):
    """Reserve manual Windows assignments before resolving the automatic ones."""
    return sorted((k for k in ('dmd','slm2') if settings[k+'EnabledCheckBox']),
                  key=lambda k: settings[k+'MonitorSpinBox'] < 0)


def optional_display_names(settings):
    if not any(settings[k+'MonitorSpinBox'] < 0 for k in windows_display_order(settings)):
        return ()
    try:
        sdk = magic.HDSLM8BitSDK(input_path(settings['slm1SdkPathEdit']))
        try:
            return sdk.list_displays()
        finally:
            sdk.close()
    except Exception:
        return ()  # The desktop outputs can also run without the Magic SDK.


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, demo=False, config_path=None, display_factory=create_display,
                 camera_factory=CameraWorker):
        super().__init__()
        uic.loadUi(str(TOOLS_ROOT / 'ui' / 'MainWindow.ui'), self)
        self.device_sections = setup_configuration_sections(self)
        self.preview_contrast = QtWidgets.QAction('增强 CCD 预览对比度',self,checkable=True)
        for widget in (self.ccdPreviewLabel,self.ccdZoomComboBox):
            widget.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)
            widget.addAction(self.preview_contrast)
        for key in DISPLAY_KEYS:
            self.setup_panel_fill(key)
        self._configuration_editors = editors(self)
        self.ccd_default_ranges = [(w.minimum(), w.maximum()) for w in
                                  (self.ccdExposureSpinBox, self.ccdGainSpinBox)]
        self.ccd_default_title = self.ccdTitleLabel.text()
        self.ccd_default_tooltip = self.ccdTitleLabel.toolTip()
        self.demo = demo
        self.display_factory, self.camera_factory = display_factory, camera_factory
        self.devices = {}
        self.device_task = None
        self.pending_devices = {}
        self.task_success = self.task_failure = None
        self.paths = {key: [] for key in DISPLAY_KEYS}
        self._paired_sequences = None
        self.indices = dict.fromkeys(DISPLAY_KEYS, 0)
        self.retry_indices = {}
        self.linked_displays = ()
        self.images = {}
        self.source_images = {}
        self.camera = None
        self.camera_ready = self.connected = self.disconnecting = self.closing = False
        self.recording = self.recording_pending = False
        self.received_frames = self.saved_frames = 0
        self.preview_fps_started_at = None
        self.preview_fps_frames = 0
        self.settings = None
        self.sync_capture_request = None
        self.batch_exposure = None
        self.capture_inputs = set()
        self.camera_parameters = {}
        self.camera_preview_packet = None
        self.next_meter_region_check = 0.
        self.remembered_cameras = {}
        self.disconnected_camera_fields = {}
        self.holography = HolographyController(self)
        self.transforms = {key: ImageTransform() for key in (*DISPLAY_KEYS, 'ccd')}
        self.panel_fills = {}
        self.inputs = LiveInputs(self)
        self.demo_directory = None
        self.timers = {}
        for key in DISPLAY_KEYS:
            timer = QtCore.QTimer(self)
            timer.setTimerType(QtCore.Qt.PreciseTimer)
            timer.timeout.connect(partial(self.guard, partial(self.advance, key)))
            self.timers[key] = timer
            getattr(self, key + 'PlayButton').clicked.connect(partial(self.guard, partial(self.play, key)))
            getattr(self, key + 'PauseButton').clicked.connect(partial(self.guard, partial(self.pause, key)))
            getattr(self, key + 'NextButton').clicked.connect(partial(self.guard, partial(self.step, key, 1)))
            getattr(self, key + 'PreviousButton').clicked.connect(partial(self.guard, partial(self.step, key, -1)))
            spin = getattr(self, key + 'FrameSpinBox')
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(partial(self.select_frame, key))
            getattr(self, key + 'InputPathEdit').editingFinished.connect(partial(self.reload_safely, key))
        self.f4321InputPathEdit.editingFinished.connect(partial(self.reload_safely, 'dmd'))
        for backend in DMD_BACKENDS:
            getattr(self, backend.enabled_field).toggled.connect(partial(self.dmd_backend_changed, backend.name))
        for name in ('dmdPixelModeComboBox', 'dmdInputRangeComboBox'):
            getattr(self, name).currentIndexChanged.connect(self.dmd_conversion_changed)
        self.dmdDitherCheckBox.toggled.connect(self.dmd_conversion_changed)
        for name in ('dmdThresholdSpinBox', 'dmdBlackLevelSpinBox', 'dmdWhiteLevelSpinBox'):
            getattr(self, name).editingFinished.connect(self.dmd_conversion_changed)
        self.dmdUploadButton.clicked.connect(partial(self.guard, self.reupload_dmd))
        for key in (*DISPLAY_KEYS, 'ccd'):
            getattr(self, key + 'ZoomComboBox').currentIndexChanged.connect(partial(self.refresh_preview, key))
            if key != 'ccd':
                getattr(self, key + 'EnabledCheckBox').toggled.connect(self.update_actions)
            getattr(self, key + 'RotationSpinBox').valueChanged.connect(partial(self.transform_changed, key))
            for suffix in ('HorizontalFlipCheckBox', 'VerticalFlipCheckBox'):
                getattr(self, key + suffix).toggled.connect(partial(self.transform_changed, key))
        for key in DISPLAY_KEYS:
            getattr(self, key + 'PreviewModeComboBox').currentIndexChanged.connect(partial(self.refresh_preview, key))
        for name in ('dmdInputPathEdit', 'slm1InputPathEdit', 'slm2InputPathEdit',
                     'slm1SdkPathEdit', 'slm2SdkPathEdit', 'ccdDllPathEdit', 'outputDirectoryEdit',
                     'f4321InputPathEdit', 'f4321DllPathEdit'):
            getattr(self, name + 'BrowseButton').clicked.connect(partial(self.browse, name))
        self.loadConfigurationButton.clicked.connect(self.load_dialog)
        self.saveConfigurationButton.clicked.connect(self.save_dialog)
        self.validateConfigurationButton.clicked.connect(partial(self.guard, self.check_parameters))
        self.enumerateDevicesButton.clicked.connect(partial(self.guard, self.enumerate_devices))
        self.connectDevicesButton.clicked.connect(partial(self.guard, self.toggle_connection))
        self.startAllButton.clicked.connect(partial(self.guard, self.start_all))
        self.stopAllButton.clicked.connect(self.stop_all)
        self.holographySetupButton.clicked.connect(self.holography.open)
        self.holographyPreviewButton.clicked.connect(self.holography.open)
        self.offset_timers = {}
        for key in DISPLAY_KEYS:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(100)
            timer.timeout.connect(partial(self.guard, partial(self.apply_offset, key)))
            self.offset_timers[key] = timer
            for suffix in PANEL_FIELDS:
                spin = getattr(self, key + suffix)
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(lambda _, timer=timer: timer.start())
                if suffix.startswith('Offset'):
                    spin.setToolTip('按原生像素平移，自动应用。越界部分裁掉；选择“完整面板”查看实际位置。')
                else:
                    mode = getattr(self, key + 'PreviewModeComboBox')
                    spin.valueChanged.connect(lambda _, mode=mode: mode.setCurrentIndex(1))
        self.synchronizeSlmsCheckBox.toggled.connect(self.update_actions)
        self.synchronizeDmdCcdCheckBox.toggled.connect(self.capture_sync_changed)
        self.slmCaptureSourceComboBox.currentIndexChanged.connect(self.slm_capture_sync_changed)
        self.ccdApplyParametersButton.clicked.connect(partial(self.guard, self.apply_camera_parameters))
        self.ccdAutoExposureCheckBox.clicked.connect(self.auto_exposure_clicked)
        self.ccdCaptureButton.clicked.connect(partial(self.guard, self.capture_manual))
        self.ccdRecordButton.clicked.connect(partial(self.guard, self.toggle_recording))
        self.outputDirectoryEdit.textChanged.connect(lambda text: self.capturePathLabel.setText('保存目录：' + text))
        self.poll_timer = QtCore.QTimer(self)
        self.poll_timer.timeout.connect(self.poll_camera)
        self.preview_fps_timer = QtCore.QTimer(self)
        self.preview_fps_timer.setInterval(1000)
        self.preview_fps_timer.timeout.connect(self.update_preview_fps)
        self.ccdActiveAreaLabel.setToolTip('最近一个统计周期的平均预览帧率，约每秒更新一次。')
        self.resize_timer = QtCore.QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self.refresh_all_previews)
        self.ccd_detail = CcdDetailController(self)
        self.capture_export = CaptureExport(self)
        self.toupcam = ToupControls(self)
        self.mainTabWidget.currentChanged.connect(self.page_changed)
        if demo:
            self.setup_demo()
        if config_path:
            apply_values(self, read_configuration(config_path))
        self.toupcam.update_interval()
        self.poll_timer.start()
        self.toupcamRoiWidget.setEnabled(self.toupcamRoiCheckBox.isChecked())
        self.sync_transform_values()
        self.update_dmd_labels()
        for key in DISPLAY_KEYS:
            self.reload_safely(key)
        self.update_actions()
        self.statusBar().showMessage('演示模式：不会加载厂商 DLL 或连接真实硬件。' if demo else '就绪：配置参数后连接设备。')

    def setup_panel_fill(self, key):
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(3)
        for suffix, label, maximum, hint in (
                ('BackgroundSpinBox', '外围', 255, '外围灰度 0–255。16 位相位图按满量程换算。'),
                ('FadeSpinBox', '渐变', 1024, '从图像边缘向外过渡到外围灰度的像素数。0 为直接填充。')):
            spin = QtWidgets.QSpinBox()
            spin.setObjectName(key + suffix)
            spin.setRange(0, maximum)
            spin.setAccessibleName(key.upper() + ' ' + label)
            spin.setToolTip(hint + (' DMD 1 位模式仅输出黑白，不使用渐变。' if key == 'dmd' else ''))
            if suffix == 'FadeSpinBox':
                spin.setSuffix(' px')
            setattr(self, spin.objectName(), spin)
            row.addWidget(QtWidgets.QLabel(label))
            row.addWidget(spin, 1)
        layout = getattr(self, key + 'ControlsLayout')
        layout.insertLayout(layout.indexOf(getattr(self, key + 'OffsetLayout')) + 1, row)

    @property
    def automation_active(self):
        return self.holography.hardware_active

    def guard(self, action, *_):
        try:
            return action()
        except Exception as exc:
            if not isinstance(exc, FrameError):
                self.stop_device_activity()
            self.statusBar().showMessage(str(exc))
            QtWidgets.QMessageBox.warning(self, '操作未完成', str(exc))
            return None

    def device_enabled(self, key, values=None):
        values = read_values(self) if values is None else values
        if key == 'ccd':
            return selected_camera(values) is not None
        return selected_dmd(values) is not None if key == 'dmd' else values[key + 'EnabledCheckBox']

    def dmd_input_field(self):
        backend = selected_dmd(read_values(self))
        return backend.input_field if backend else 'dmdInputPathEdit'

    def dmd_backend_changed(self, name, checked):
        if checked:
            for backend in DMD_BACKENDS:
                if backend.name != name:
                    control = getattr(self, backend.enabled_field)
                    with QtCore.QSignalBlocker(control):
                        control.setChecked(False)
        if hasattr(self, 'poll_timer'):
            self.update_dmd_labels()
            self.reload_safely('dmd')

    def update_dmd_labels(self):
        backend = selected_dmd(read_values(self))
        self.dmdTitleLabel.setText(backend.title if backend else 'DMD · 未启用')
        is_network = backend is not None and backend.name == 'f4321'
        self.dmdUploadButton.setVisible(is_network)
        self.dmdDeviceInfoLabel.setVisible(is_network)
        self.dmdShowCursorCheckBox.setVisible(not is_network)
        self.dmdImportImagesButton.setVisible(not is_network)
        self.dmdTestPatternButton.setVisible(not is_network)
        self.dmdPanelInfoLabel.setToolTip('缓存 BMP · 原始像素' if is_network else '原始像素 · 居中输出')
        self.update_conversion_controls()

    def update_conversion_controls(self):
        mode = self.dmdPixelModeComboBox.currentText()
        convert = mode != '保持原图'
        binary = mode == '1 位二值'
        self.dmdDitherCheckBox.setEnabled(binary)
        self.dmdThresholdSpinBox.setEnabled(binary and not self.dmdDitherCheckBox.isChecked())
        self.dmdInputRangeComboBox.setEnabled(convert)
        custom = convert and self.dmdInputRangeComboBox.currentText() == '自定义范围'
        self.dmdBlackLevelSpinBox.setEnabled(custom)
        self.dmdWhiteLevelSpinBox.setEnabled(custom)

    def dmd_conversion_changed(self, *_):
        self.update_conversion_controls()
        if hasattr(self, 'poll_timer'):
            self.reload_safely('dmd')

    def network_dmd(self):
        device = self.devices.get('dmd')
        return device if self.f4321EnabledCheckBox.isChecked() and device is not None else None

    def start_device_task(self, action, success, failure):
        if self.device_task is not None:
            raise ValueError('设备正在连接或上传，请等待完成。')
        self.task_success, self.task_failure = success, failure
        self.device_task = DeviceTask(action, self)
        self.device_task.finished.connect(self.finish_device_task)
        self.device_task.start()
        self.update_actions()

    def finish_device_task(self):
        task, self.device_task = self.device_task, None
        success, failure = self.task_success, self.task_failure
        self.task_success = self.task_failure = None
        cancelled = task.isInterruptionRequested() or self.closing
        try:
            if task.error or cancelled:
                failure(task.error or '设备操作已取消。')
            else:
                try:
                    success(task.result)
                except Exception as exc:
                    failure(str(exc))
        finally:
            task.deleteLater()
            self.update_actions()
            if self.closing and self.camera is None and not self.devices and not self.pending_devices:
                self.close()

    def setup_demo(self):
        self.demo_directory = tempfile.TemporaryDirectory(prefix='optical_gui_demo_')
        root = Path(self.demo_directory.name)
        for key, size in [('dmd', 640), ('slm1', 768), ('slm2', 432)]:
            folder = root / key
            folder.mkdir()
            y, x = np.indices((size, size))
            for index in range(3):
                pixels = (((x + index * 16) // 32 + y // 32) % 2 * 128).astype(np.uint8)
                Image.fromarray(pixels).save(folder / f'{index + 1:04d}.png')
            getattr(self, key + 'InputPathEdit').setText(str(folder))
            if key == 'dmd':
                self.f4321InputPathEdit.setText(str(folder))
        self.outputDirectoryEdit.setText('output/gui_demo')
        self.setWindowTitle('MainWindow · 演示模式（未连接真实硬件）')

    def browse(self, name):
        current = getattr(self, name).text()
        if name.endswith('InputPathEdit'):
            menu = QtWidgets.QMenu(self)
            image_action = menu.addAction('选择单张图像')
            directory_action = menu.addAction('选择图像目录')
            action = menu.exec_(QtGui.QCursor.pos())
            if action == image_action:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '选择图像', current,
                    'Images (*.png *.bmp *.jpg *.jpeg *.tif *.tiff)')
            elif action == directory_action:
                path = QtWidgets.QFileDialog.getExistingDirectory(self, '选择图像目录', current)
            else:
                return
        elif name in ('ccdDllPathEdit', 'f4321DllPathEdit', 'toupcamDllPathEdit'):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '选择设备 DLL', current, 'DLL (*.dll)')
        else:
            path = QtWidgets.QFileDialog.getExistingDirectory(self, '选择目录', current)
        if path:
            getattr(self, name).setText(path)
            if name.endswith('InputPathEdit'):
                self.reload_safely('dmd' if name == 'f4321InputPathEdit' else name.split('Input')[0])

    def load_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '载入配置', '', 'JSON (*.json)')
        if path:
            self.guard(partial(self.load_config, Path(path)))

    def load_config(self, path):
        if self.connected or self.camera is not None or self.device_task is not None:
            raise ValueError('请先断开设备，再载入配置。')
        self.stop_device_activity()
        apply_values(self, read_configuration(path))
        # An explicitly loaded configuration takes precedence over cached values.
        self.disconnected_camera_fields.clear()
        self.toupcam.update_interval()
        self.toupcamRoiWidget.setEnabled(self.toupcamRoiCheckBox.isChecked())
        self.sync_transform_values()
        self.update_dmd_labels()
        for key in DISPLAY_KEYS:
            self.reload_safely(key)
        self.statusBar().showMessage(f'已载入配置：{path}')

    def save_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '保存配置', 'optical_config.json', 'JSON (*.json)')
        if path:
            self.guard(lambda: write_configuration(Path(path), read_values(self)))

    def reload_safely(self, key):
        if self.device_task is not None or self.automation_active:
            return
        if key in self.devices:
            if key == 'dmd' and self.network_dmd() is not None:
                return
            field = self.dmd_input_field() if key == 'dmd' else key + 'InputPathEdit'
            self.inputs.import_safely({key: getattr(self, field).text()})
            return
        try:
            self.load_sequence(key)
        except InterruptedError as exc:
            field = self.inputs.field(key)
            getattr(self, field).setText(self.inputs.loaded_sources.get(field, ''))
            self.statusBar().showMessage(str(exc))
        except Exception as exc:
            self.paths[key] = []
            if self.holography.dialog:
                self.holography.dialog.sync_input_sizes(key)
            self.images.pop(key, None)
            self.source_images.pop(key, None)
            getattr(self, key + 'PreviewLabel').setText('未载入图像')
            getattr(self, key + 'TotalFramesLabel').setText('/ —')
            self.statusBar().showMessage(f'{key.upper()}：{exc}')
        self.update_actions()

    def load_sequence(self, key):
        self.pause(key)
        field = self.inputs.field(key)
        text = getattr(self, field).text()
        values = read_values(self)
        paths = indexed_paths(self, key, input_path(text))
        prepared = self.inputs.prepare_index(key, 0, values, paths)
        self.inputs.loaded_sources[field] = text
        self.inputs.install_sequence(key, paths, 0, prepared)

    def validate(self):
        values = read_values(self)
        selected_dmd(values)
        enabled = [key for key in (*DISPLAY_KEYS, 'ccd') if self.device_enabled(key, values)]
        if not enabled:
            raise ValueError('请至少启用一个设备。')
        if values['synchronizeDmdCcdCheckBox']:
            if 'dmd' not in enabled or 'ccd' not in enabled:
                raise ValueError('DMD 同步采集需要同时启用 DMD 和 CCD。')
        source = self.slm_capture_source()
        if source:
            if values['synchronizeDmdCcdCheckBox']:
                raise ValueError('DMD 和 SLM 同步采集只能选择一个来源。')
            if source not in enabled or 'ccd' not in enabled:
                raise ValueError(f'{source.upper()} 同步采集需要同时启用该 SLM 和相机。')
        for key in DISPLAY_KEYS:
            if key == 'dmd' and key in enabled and values['f4321EnabledCheckBox']:
                self.load_sequence(key)
        input_path(values['outputDirectoryEdit'])
        if 'dmd' in enabled:
            options = DmdImageOptions.from_settings(values)
            if values['f4321EnabledCheckBox']:
                if options.pixel_mode == 'original':
                    raise ValueError('F4321 输入请选择“8 位灰度”或“1 位二值”。')
                for name in ('f4321LocalIpEdit', 'f4321TargetIpEdit'):
                    ipaddress.IPv4Address(values[name].strip())
                if not self.demo and not input_path(values['f4321DllPathEdit']).is_file():
                    raise FileNotFoundError('F4321 DLL 不存在，请选择 F4321_HS.dll。')
        if not self.demo:
            for key, field, suffix in [('slm2', 'slm2SdkPathEdit', 'SecondDll.dll'),
                                       ('slm1', 'slm1SdkPathEdit', 'HDSLMFunc.dll'),
                                       ('ccd', 'toupcamDllPathEdit' if selected_camera(values) == 'toupcam' else 'ccdDllPathEdit', '')]:
                if key in enabled:
                    sdk_path = input_path(values[field])
                    if suffix:
                        sdk_path /= suffix
                    if not sdk_path.is_file():
                        raise FileNotFoundError(f'{key.upper()} SDK 不存在：{sdk_path}')
        return values

    def check_parameters(self):
        self.validate()
        message = '连接参数检查通过。普通 DMD / SLM 无需输入图像即可连接；图像在导入、播放时另行检查。'
        self.statusBar().showMessage(message)
        QtWidgets.QMessageBox.information(self, '参数检查', message)

    def pairs_match(self, paths=None):
        # Imports replace whole lists. Avoid rescanning all filenames on each
        # camera update and on every playback step.
        paths = self.paths if paths is None else paths
        left, right = paths['slm1'], paths['slm2']
        pair = self._paired_sequences
        if pair is None or pair[0] is not left or pair[1] is not right:
            match = len(left) == len(right) and all(a.stem == b.stem for a, b in zip(left, right))
            self._paired_sequences = (left, right, match)
        return self._paired_sequences[2]

    def validate_pairs(self):
        if not self.pairs_match():
            raise ValueError('同步播放要求 SLM1 与 SLM2 的文件主干名称及顺序一致。')

    def enumerate_devices(self):
        if self.demo:
            QtWidgets.QMessageBox.information(self, '演示设备', 'DMD、SLM1、SLM2：虚拟显示区域\nCCD：合成图像源\n未访问真实 SDK。')
            return
        lines = ['编号说明：DMD / SLM2 使用 Windows monitor；SLM1 使用 SDK ID。两者按显示区域匹配，不能互换。']
        monitors, magic_displays = [], []
        if self.f4321EnabledCheckBox.isChecked():
            lines.append(f'F4321：按配置网络地址查询 {self.f4321TargetIpEdit.text()}:{self.f4321TargetPortSpinBox.value()}；点击“连接设备”读取型号、面板尺寸并上传图像。')
        try:
            monitors = zkwx.enumerate_monitors()
            for monitor in monitors:
                suffix = ' [主屏]' if monitor.primary else ''
                lines.append(f'Windows monitor {monitor.index}: {monitor.width}×{monitor.height} @ ({monitor.left}, {monitor.top}){suffix}')
        except Exception as exc:
            lines.append(f'显示器枚举失败：{exc}')
        for enabled, factory, field, method, description in [
            (self.slm1EnabledCheckBox.isChecked(), magic.HDSLM8BitSDK, 'slm1SdkPathEdit', 'list_displays', 'SLM1'),
            (self.ccdEnabledCheckBox.isChecked(), dvp.DvpApi, 'ccdDllPathEdit', 'list_devices', 'CCD'),
        ]:
            if not enabled:
                continue
            api = None
            try:
                api = factory(input_path(getattr(self, field).text()))
                devices = getattr(api, method)()
                if description == 'SLM1':
                    magic_displays = devices
                lines.append(f'SLM1 SDK：{len(devices)} 个显示目标（含普通显示器）' if description == 'SLM1'
                             else f'{description}：{len(devices)} 个设备')
                for index, device in enumerate(devices):
                    if description == 'CCD':
                        identity = camera_identity(device)
                        lines.append(f'  {index}: {identity["friendly_name"] or "未命名"} / 型号：{identity["model"] or "未知"} / 序列号：{identity["serial"] or "未知"}')
                    else:
                        lines.append(f'  SDK ID {device.index}: {device.name} / {device.width}×{device.height} @ ({device.left}, {device.top})')
                        matches = [m.index for m in monitors if
                                   (m.left, m.top, m.width, m.height) ==
                                   (device.left, device.top, device.width, device.height)]
                        lines.append(f'    对应 Windows monitor {matches[0]}' if len(matches) == 1
                                     else '    Windows monitor 无法唯一匹配，请检查扩展显示和缩放')
            except Exception as exc:
                lines.append(f'{description} 枚举失败：{exc}')
            finally:
                if api is not None:
                    api.close()
        values = read_values(self)
        reserved = []
        if values['slm1EnabledCheckBox'] and magic_displays:
            try:
                index = values['slm1DisplaySpinBox']
                reserved.append(select_display(magic_displays,None if index < 0 else index))
            except (ValueError, RuntimeError) as exc:
                lines.append(f'SLM1 选择待确认：{exc}')
        elif not values['slm1EnabledCheckBox']:
            magic_displays = optional_display_names(values)
        for key in windows_display_order(values):
            index = values[key+'MonitorSpinBox']
            try:
                chosen = select_monitor(monitors,None if index < 0 else index,label=key.upper(),
                    displays=magic_displays,occupied=[(m.left,m.top,m.width,m.height) for m in reserved])
                reserved.append(chosen)
                if index < 0:
                    lines.append(f'{key.upper()} 自动选择 → Windows monitor {chosen.index}')
            except (ValueError, RuntimeError) as exc:
                lines.append(f'{key.upper()} 选择待确认：{exc}')
        if self.toupcamEnabledCheckBox.isChecked():
            self.toupcam.enumerate(lines)
            return
        QtWidgets.QMessageBox.information(self, '设备枚举', '\n'.join(lines))

    def toggle_connection(self):
        if self.device_task is not None:
            self.device_task.requestInterruption()
            self.statusBar().showMessage('正在取消设备连接或上传，等待 SDK 释放资源。')
        elif self.connected or self.camera is not None or self.devices:
            self.disconnect_devices()
        else:
            self.connect_devices()

    def connect_devices(self):
        if self.device_task is not None:
            raise ValueError('设备操作尚未完成。')
        self.stop_device_activity()
        settings = self.validate()
        devices = {}
        try:
            # Resolve named and explicitly assigned panels before automatic selection.
            order = DISPLAY_KEYS
            named_displays = ()
            if self.display_factory is create_display and not self.demo:
                order = ['slm1', *windows_display_order(settings)]
                if settings['f4321EnabledCheckBox']:
                    order.append('dmd')
                if not settings['slm1EnabledCheckBox']:
                    named_displays = optional_display_names(settings)
            for key in order:
                if self.device_enabled(key, settings):
                    paths = self.paths[key] if key == 'dmd' and settings['f4321EnabledCheckBox'] else []
                    if self.display_factory is create_display:
                        occupied = [device.geometry for device in devices.values() if device.geometry is not None]
                        devices[key] = self.display_factory(key, settings, paths, self.demo,
                                                            occupied=occupied, displays=named_displays)
                        if key == 'slm1' and not self.demo:
                            named_displays = devices[key].named_displays
                    else:
                        devices[key] = self.display_factory(key, settings, paths, self.demo)
            geometries = [device.geometry for device in devices.values() if device.geometry is not None]
            if len(set(geometries)) != len(geometries):
                raise ValueError('DMD、SLM1、SLM2 不能使用同一个显示区域，请修改设备编号。')
            for key, device in devices.items():
                if key != 'dmd' or not settings['f4321EnabledCheckBox']:
                    device.open()
        except Exception:
            for device in devices.values():
                try:
                    device.close()
                except Exception:
                    pass
            raise
        if settings['f4321EnabledCheckBox']:
            self.pending_devices = devices
            self.dmdStateLabel.setText('● 连接 / 上传中')
            self.dmdDeviceInfoLabel.setText('正在准备 BMP…')
            self.statusBar().showMessage('正在连接 F4321 并上传转换后的图像；可取消。')
            self.start_device_task(lambda cancel: devices['dmd'].open(cancel),
                lambda _: self.complete_connection(settings, devices), self.connection_failed)
            return
        self.complete_connection(settings, devices)

    def connection_failed(self, message):
        retained = {}
        for key, device in {**self.pending_devices, **self.devices}.items():
            try:
                device.close()
            except Exception as exc:
                retained[key] = device
                message += f'；{key} 关闭失败：{exc}，请重试断开。'
        self.pending_devices = {}
        self.devices = retained
        self.connected = bool(retained)
        self.dmdStateLabel.setText('● 连接未完成')
        self.dmdDeviceInfoLabel.setText('未就绪，请检查连接')
        self.statusBar().showMessage(message)
        if not self.closing:
            QtWidgets.QMessageBox.warning(self, 'F4321 连接 / 上传失败', message)

    def complete_connection(self, settings, devices):
        self.pending_devices = {}
        self.settings, self.devices = settings, devices
        self.connected = True
        self.saved_frames = self.received_frames = 0
        self.reset_preview_fps()
        for key, device in devices.items():
            if device.output is not None:
                device.output.closed.connect(self.disconnect_devices)
            getattr(self, key + 'StateLabel').setText('● 演示设备' if self.demo else '● 已连接')
            if device.geometry is not None:
                display = device.display
                identifier = f'SDK ID {display.index} / {display.name}' if key == 'slm1' else f'Windows monitor {display.index}'
                getattr(self, key + 'StateLabel').setToolTip(
                    f'实际选择：{identifier}\n{display.width}×{display.height} @ ({display.left}, {display.top})')
            if key == 'dmd' and settings['f4321EnabledCheckBox']:
                index = self.inputs.reconnect_index(key, self.paths[key], settings['f4321InputPathEdit'])
                if index is not None:
                    device.show(self.paths[key][index], settings)
                    self.indices[key] = index
                    with QtCore.QSignalBlocker(self.dmdFrameSpinBox):
                        self.dmdFrameSpinBox.setValue(index + 1)
                self.render_frame(key, self.indices[key])
        try:
            self.inputs.initialize()
        except Exception:
            self.disconnect_devices()
            raise
        network = self.network_dmd()
        if network is not None:
            self.dmdDeviceInfoLabel.setText(f'缓存就绪 · {len(self.paths["dmd"])} 张')
            self.dmdDeviceInfoLabel.setToolTip(network.info_text)
        try:
            if self.device_enabled('ccd', settings):
                self.camera = self.camera_factory(settings, self.demo, parent=self)
                self.camera.ready.connect(self.on_camera_ready)
                self.camera.parametersChanged.connect(self.on_camera_parameters)
                self.camera.streamChanged.connect(self.toupcam.stream_changed)
                self.camera.failed.connect(self.on_camera_error)
                self.camera.warning.connect(self.on_camera_warning)
                self.camera.captured.connect(self.on_capture)
                self.camera.captureFinished.connect(self.on_sync_capture_finished)
                self.camera.recordingChanged.connect(self.on_recording)
                self.camera.finished.connect(self.on_camera_finished)
                self.ccdStateLabel.setText('● 连接中')
                self.camera.start()
        except Exception:
            self.disconnect_devices()
            if self.camera is not None and not self.camera.isRunning():
                self.on_camera_finished()
            raise
        self.sessionHintLabel.setText('当前实验：' + settings['sessionNameEdit'])
        self.mainTabWidget.setCurrentIndex(1)
        self.update_actions()

    def on_camera_ready(self, parameters):
        if self.disconnecting:
            return
        self.camera_ready = True
        self.camera_parameters = dict(parameters)
        if self.holography.dialog is not None:
            self.holography.dialog.camera_connected(parameters)
        self.toupcam.ready(parameters)
        self.ccd_detail.start_session(parameters.get('camera', {}), self.settings or {})
        self.reset_preview_fps()
        self.preview_fps_started_at = time.monotonic()
        self.preview_fps_timer.start()
        identity = parameters.get('camera', {})
        if not self.demo:
            self.ccdTitleLabel.setText('相机 · ' + (identity.get('model') or '型号未返回'))
            self.ccdTitleLabel.setToolTip(
                f'实际型号：{identity.get("model") or "未知"}\n'
                f'序列号：{identity.get("serial") or "未知"}\n'
                f'设备名称：{identity.get("friendly_name") or "未命名"}')
        else:
            self.ccdTitleLabel.setText('相机 · 演示')
            self.ccdTitleLabel.setToolTip('演示模式：使用合成图像，未连接真实相机。')
        fields = self.camera_field_values()
        self.on_camera_parameters(parameters)
        remembered = self.remembered_cameras.get(self.camera_memory_key())
        if remembered:
            desired = {key: remembered[key] if self.disconnected_camera_fields.get(key) == fields[key]
                       else fields[key] for key in CAMERA_CONTROLS}
        else:
            desired = {**parameters, 'auto': not self.demo or parameters['auto']}
        if self.camera is not None and (desired['auto'] or any(
                desired[key] != parameters[key] for key in CAMERA_CONTROLS)):
            self.camera.submit('parameters', desired['exposure'], desired['gain'], desired['auto'])
        self.ccdStateLabel.setText('● 演示图像源' if self.demo else '● 已连接')
        self.update_actions()

    def camera_field_values(self):
        return dict(exposure=self.ccdExposureSpinBox.value(), gain=self.ccdGainSpinBox.value(),
                    auto=self.ccdAutoExposureCheckBox.isChecked())

    def camera_memory_key(self):
        backend = selected_camera(self.settings or {})
        identity = self.camera_parameters.get('camera', {})
        identifier = identity.get('serial') or identity.get('id')
        if self.demo:
            return ('demo', backend)
        return (backend, identifier) if identifier and backend else None

    def remember_camera(self):
        key = self.camera_memory_key()
        if key is None or not self.camera_ready:
            return
        values = {name: self.camera_parameters[name] for name in CAMERA_CONTROLS}
        self.remembered_cameras[key] = values
        self.ccdExposureSpinBox.setValue(values['exposure'])
        self.ccdGainSpinBox.setValue(values['gain'])
        self.ccdAutoExposureCheckBox.setChecked(values['auto'])

    def on_camera_parameters(self, parameters):
        self.camera_parameters.update(parameters)
        for field, key, default in [(self.ccdExposureSpinBox, 'exposure_range', self.ccd_default_ranges[0]),
                                    (self.ccdGainSpinBox, 'gain_range', self.ccd_default_ranges[1])]:
            field.setRange(*parameters.get(key, default))
        self.ccdExposureSpinBox.setValue(parameters['exposure'])
        self.ccdGainSpinBox.setValue(parameters['gain'])
        self.ccdAutoExposureCheckBox.setChecked(parameters['auto'])
        self.statusBar().showMessage('已读取 CCD 当前曝光和增益。')

    def on_camera_error(self, message):
        self.disconnect_devices()
        self.statusBar().showMessage('CCD 错误：' + message)
        if not self.closing:
            QtWidgets.QMessageBox.warning(self, 'CCD 连接 / 采集失败', message)

    def on_camera_warning(self, message):
        self.statusBar().showMessage(message)
        self.ccdStateLabel.setText('● ' + message[:50])

    def disconnect_devices(self, *_):
        if self.holography.hardware_active:
            self.holography.disconnect_after = True
            self.holography.cancel()
            return
        if self.device_task is not None:
            self.device_task.requestInterruption()
            return
        if self.disconnecting:
            return
        self.holography.pending_alignment = None
        if self.holography.dialog is not None:
            self.holography.dialog.update_controls()
        self.remember_camera()
        for key in self.devices:
            self.inputs.remember_frame(key)
        self.disconnecting = True
        self.stop_device_activity()
        devices, self.devices = self.devices, {}
        for key, device in devices.items():
            try:
                device.close()
            except Exception as exc:
                self.statusBar().showMessage(f'{key} 关闭失败：{exc}')
                self.devices[key] = device
            getattr(self, key + 'StateLabel').setText('● 关闭失败，请重试' if key in self.devices else '● 未连接')
            if key not in self.devices:
                getattr(self, key + 'StateLabel').setToolTip('')
        self.connected, self.camera_ready = bool(self.devices), False
        if self.camera is not None:
            self.camera.requestInterruption()
        else:
            self.disconnecting = False
        self.update_actions()

    def on_camera_finished(self):
        source = self.capture_source()
        if source:
            self.pause(source)
        worker, self.camera = self.camera, None
        if worker is not None:
            worker.deleteLater()
        self.camera_ready = self.recording = self.recording_pending = False
        self.disconnecting = False
        self.ccdStateLabel.setText('● 未连接')
        self.inputs.preview.reset()
        self.ccd_detail.clear()
        self.toupcam.disconnected()
        self.camera_parameters = {}
        self.camera_preview_packet = None
        for control, limits in zip((self.ccdExposureSpinBox, self.ccdGainSpinBox), self.ccd_default_ranges):
            control.setRange(*limits)
        self.disconnected_camera_fields = self.camera_field_values()
        self.reset_preview_fps()
        self.ccdTitleLabel.setText(self.ccd_default_title)
        self.ccdTitleLabel.setToolTip(self.ccd_default_tooltip)
        self.update_actions()
        if self.closing:
            self.close()

    def group_for(self, key):
        if key in self.linked_displays:
            return self.linked_displays
        group = self.inputs.group(key)
        if len(group) == 2:
            self.validate_pairs()
        return group

    def render_frame(self, key, index):
        self.publish_frame(key, self.prepare_frame(key, index))

    def frame_display(self, key):
        return self.devices[key].display if key in self.devices else zkwx.Monitor(0, 0, 0, 1920, 1080, False)

    def prepare_frame(self, key, index, values=None, path=None):
        """Prepare and validate without changing the preview or hardware."""
        values = read_values(self) if values is None else values
        path = self.paths[key][index] if path is None else path
        transform = ImageTransform.from_settings(values, key)
        fill = PanelFill.from_settings(values, key)
        display = self.frame_display(key)
        opened = prepare_image(path, DmdImageOptions.from_settings(values)) if key == 'dmd' else Image.open(path)
        with opened as original:
            size = transform.output_size(original.size)
            if key == 'dmd' and values.get('f4321EnabledCheckBox') and key not in self.devices:
                display = zkwx.Monitor(0, 0, 0, max(1920, size[0]), max(1080, size[1]), False)
            origin = frame_origin(key, size, display, values)
            with transform.apply_pil(original, fill=fill.color(original.mode)) as transformed:
                source = pil_image_qimage(transformed)
            if fill.enabled:
                with fill.canvas(original, transform, (display.width, display.height), origin) as panel:
                    canvas = pil_image_qimage(panel)
            else:
                canvas = QtGui.QImage(display.width, display.height, QtGui.QImage.Format_ARGB32)
                canvas.fill(QtCore.Qt.black)
                painter = QtGui.QPainter(canvas)
                painter.drawImage(origin[0], origin[1], source)
                painter.end()
        return source, canvas, origin, display, path, transform, fill

    def publish_frame(self, key, prepared):
        source, canvas, origin, display, path, transform, fill = prepared
        self.transforms[key] = transform
        self.panel_fills[key] = {'gray': fill.gray, 'fade_px': fill.width}
        self.source_images[key] = source
        self.images[key] = canvas
        self.refresh_preview(key)
        getattr(self, key + 'FrameInfoLabel').setText('文件：' + path.name)
        getattr(self, key + 'FrameInfoLabel').setToolTip(str(path))
        unknown_panel = key == 'dmd' and self.f4321EnabledCheckBox.isChecked() and key not in self.devices
        getattr(self, key + 'PanelInfoLabel').setText('面板待连接' if unknown_panel else f'面板 {display.width} × {display.height}')
        getattr(self, key + 'ActiveAreaLabel').setText(f'有效区 {source.width()} × {source.height()}')
        getattr(self, key + 'ActiveAreaLabel').setToolTip(f'有效区左上角：({origin[0]}, {origin[1]}) 面板像素')

    def show_frame(self, key, index, capture=False):
        values = read_values(self)
        group = self.group_for(key)
        source = self.capture_source() if capture else None
        if source in group:
            self.require_capture_sync_ready()
            if self.sync_capture_request is not None:
                raise ValueError('请等待当前图案采集保存完成。')
        if any(not self.paths[target] for target in group):
            raise ValueError(f'{key.upper()} 未载入图像。')
        # Prepare all changing patterns before sending any of them. A single
        # input stays fixed even when the other devices have many frames.
        indices = {k: (0 if len(self.paths[k]) == 1 else index) for k in group}
        try:
            prepared = {k: self.inputs.prepare_index(k, i, values) for k, i in indices.items()
                        if not (index and len(self.paths[k]) == 1 and k not in self.inputs.tests)}
        except FrameError as exc:
            self.pause(key)
            if capture:
                # Resume at the unreadable frame, never recapture the last saved one.
                self.retry_indices[group[0]] = index
            spin = getattr(self, key + 'FrameSpinBox')
            with QtCore.QSignalBlocker(spin):
                spin.setValue(self.indices[key] + 1)
            raise FrameError(f'{exc}\n已暂停并保留当前画面。可修复文件后重试，或输入其他帧号跳转。') from exc
        # Send the DMD last. No capture is queued until all outputs succeed.
        for target in sorted(prepared, key=lambda k: k == 'dmd'):
            if target in self.devices:
                self.devices[target].show(self.paths[target][indices[target]], values)
        for target, (frame,size) in prepared.items():
            self.indices[target] = indices[target]
            self.retry_indices.pop(target, None)
            spin = getattr(self, target + 'FrameSpinBox')
            with QtCore.QSignalBlocker(spin):
                spin.setValue(indices[target] + 1)
            self.publish_frame(target, frame)
            if size != self.inputs.source_sizes.get(target):
                self.inputs.source_sizes[target] = size
                if self.holography.dialog:
                    self.holography.dialog.sync_input_sizes(target)
            self.inputs.tests.pop(target, None)
            if target not in self.devices and self.inputs.remembered_frames:
                self.inputs.remember_frame(target)
        if source in group:
            self.queue_capture(self.paths[source][indices[source]].stem + '.png', automatic=True, source=source)

    def interval(self, key):
        return getattr(self, key + 'IntervalSpinBox').value()

    def play(self, key, *, linked=()):
        if self.device_task is not None:
            raise ValueError('设备正在连接或上传。')
        if self.linked_displays:
            return
        group = linked or self.group_for(key)
        source = self.capture_source()
        if not linked and source=='dmd' and key=='dmd':
            active = tuple(k for k in DISPLAY_KEYS if k in self.devices and self.paths[k])
            if len(active)>1:
                return self.play_linked(active)
        if not linked and source in group:
            # Include modulators already playing when the capture source starts.
            active = set(group)
            for other, timer in self.timers.items():
                if timer.isActive():
                    active.update(self.group_for(other))
            if 'dmd' in active and len(active) > 1:
                return self.play_linked(tuple(k for k in DISPLAY_KEYS if k in active))
        master = group[0]
        if self.connected and any(target not in self.devices for target in group):
            raise ValueError('目标显示设备未连接。')
        if not self.paths[master]:
            raise ValueError('请先载入图像。')
        if 'dmd' in group and self.network_dmd() is not None:
            period_us = self.f4321ExposureSpinBox.value() + self.f4321DarkTimeSpinBox.value()
            if self.interval('dmd') * 1000000 < period_us:
                raise ValueError('F4321 切图间隔不能小于一张图像的曝光与暗场时间之和。')
        if source in group:
            names = [p.stem.casefold() for p in self.paths[source]]
            if len(names) != len(set(names)):
                raise ValueError(f'{source.upper()} 序列存在相同主文件名，无法一一对应保存。')
            # Display input changes pause playback. Resolve paths once per run.
            self.capture_inputs = {p.resolve() for paths in self.paths.values() for p in paths}
        if linked:
            for target in group:
                self.pause(target)
            self.linked_displays = linked
        else:
            self.pause(master)
        index = self.indices[master]
        if index == len(self.paths[master]) - 1:
            index = 0
        index = self.retry_indices.get(master,index)
        if source in group and self.ccdAutoExposureCheckBox.isChecked():
            try:
                self.require_capture_sync_ready()
                self.show_frame(master,index,capture=False)
                self.holography.prepare_batch(master,partial(self.begin_playback,master,index,linked,group))
            except Exception:
                self.pause(master)
                raise
            return
        self.begin_playback(master,index,linked,group)

    def begin_playback(self,master,index,linked,group):
        try:
            self.show_frame(master,index,capture=True)
        except Exception:
            self.pause(master)
            raise
        interval = self.interval('dmd' if linked else master)
        self.timers[master].start(max(1, round(interval * 1000)))
        label = '联合播放（DMD 间隔）' if linked else ('设备播放' if self.connected else '本地预览')
        self.statusBar().showMessage(label + ' · ' + ' + '.join(k.upper() for k in group))
        self.update_actions()

    def advance(self, key):
        if key in self.linked_displays and key != self.linked_displays[0]:
            return
        request = self.sync_capture_request
        if request is not None and request.metadata['capture_master'] == key:
            return  # Hold every participating display until the PNG is saved.
        index = self.indices[key] + 1
        if index >= len(self.paths[key]):
            if (key == 'dmd' or key in self.linked_displays) and self.dmdLoopCheckBox.isChecked():
                index = 0
            else:
                self.pause(key)
                if key == 'slm2' and not self.slm2HoldLastFrameCheckBox.isChecked() and 'slm2' in self.devices:
                    self.devices[key].blank()
                return
        self.show_frame(key, index, capture=True)

    def pause(self, key, *_):
        if key in self.linked_displays:
            targets, self.linked_displays = self.linked_displays, ()
        else:
            targets = self.inputs.group(key)
        for target in targets:
            self.timers[target].stop()
        if self.batch_exposure and self.batch_exposure[0] in targets:
            self.restore_batch_exposure()
        if (self.sync_capture_request is not None
                and self.sync_capture_request.metadata['capture_source'] in targets):
            self.cancel_sync_capture()
        # Hold the selected F4321 image by letting its bit planes keep cycling.
        # A board Stop would freeze/end the PWM needed for eight-bit grayscale.
        # stop_all/disconnect explicitly stop board playback instead.
        if hasattr(self, 'poll_timer'):
            self.update_actions()

    def step(self, key, delta):
        self.pause(key)
        index = min(max(self.indices[key] + delta, 0), len(self.paths[key]) - 1)
        self.show_frame(key, index)

    def select_frame(self, key, value):
        if not self.paths[key]:
            return
        def select():
            self.pause(key)
            self.show_frame(key, value - 1)
        self.guard(select)

    def start_all(self):
        if not self.connected:
            raise ValueError('请先连接设备。')
        active = tuple(k for k in DISPLAY_KEYS if k in self.devices and self.paths[k])
        source = self.capture_source()
        if source:
            self.require_capture_sync_ready()
            if source not in active:
                raise ValueError(f'{source.upper()} 同步采集需要先加载图像。')
        if 'dmd' in active and len(active) > 1:
            return self.play_linked(active)
        started = set()
        for key in active:
            if key not in started:
                self.play(key)
                started.update(self.group_for(key))

    def play_linked(self, active):
        source = self.capture_source()
        count = max(len(self.paths[k]) for k in active)
        if any(len(self.paths[k]) not in (1, count) for k in active):
            sizes = '，'.join(f'{k.upper()} {len(self.paths[k])} 张' for k in active)
            raise ValueError(f'联合播放要求多张序列数量一致，单张可固定。当前为 {sizes}。')
        if source and len(self.paths[source]) != count:
            raise ValueError('采集命名来源只有一张图，请选择播放多张图的设备作为同步采集来源。')
        if source:
            names = [p.stem.casefold() for p in self.paths[source]]
            for key in active:
                if key != source and len(self.paths[key]) > 1:
                    for index,(name,path) in enumerate(zip(names,self.paths[key]),1):
                        if path.stem.casefold() != name:
                            raise ValueError(f'同步采集第 {index} 张名称不匹配：{source.upper()} {name} / {key.upper()} {path.stem}')
        elif self.synchronizeSlmsCheckBox.isChecked() and len(active)==3 and all(len(self.paths[k])>1 for k in ('slm1','slm2')):
            self.validate_pairs()
        # The timer owner must have the whole sequence. Prefer DMD on ties.
        master = next(k for k in active if len(self.paths[k]) == count)
        self.play(master, linked=(master,) + tuple(k for k in active if k != master))

    def stop_all(self, *_):
        if self.holography.active and not self.holography.hardware_active:
            self.holography.cancel()
        self.stop_device_activity()

    def stop_device_activity(self):
        self.linked_displays = ()
        self.cancel_sync_capture()
        self.restore_batch_exposure()
        if self.holography.hardware_active:
            self.holography.cancel()
        for timer in self.timers.values():
            timer.stop()
        if self.device_task is not None:
            self.device_task.requestInterruption()
        network = self.network_dmd()
        if network is not None and self.device_task is None:
            try:
                network.stop()
            except Exception as exc:
                self.statusBar().showMessage(f'F4321 停止失败：{exc}')
        if self.camera is not None:
            self.camera.submit('cancel_captures')
            self.camera.submit('record_stop')
        if hasattr(self, 'poll_timer'):
            self.update_actions()

    def restore_batch_exposure(self):
        if self.batch_exposure:
            _,settings,_ = self.batch_exposure
            self.batch_exposure = None
            if self.camera is not None:
                self.camera.submit('parameters',settings['ccdExposureSpinBox'],settings['ccdGainSpinBox'],True)

    def apply_offset(self, key='slm2'):
        if not self.transform_editable(key):
            return
        values = read_values(self)
        if key == 'dmd' and self.network_dmd() is not None:
            self.reupload_dmd()
            return
        if key in self.devices:
            self.inputs.restore_display(key, values)
        elif self.paths[key]:
            self.render_frame(key, self.indices[key])
        if self.settings is not None:
            for suffix in PANEL_FIELDS:
                self.settings[key + suffix] = values[key + suffix]

    def reupload_dmd(self):
        network = self.network_dmd()
        if network is None:
            raise ValueError('请先连接 F4321 DMD。')
        if self.device_task is not None:
            raise ValueError('正在上传，请等待完成。')
        self.stop_device_activity()
        values = read_values(self)
        previous = self.transforms['dmd']
        index = self.indices['dmd']
        self.dmdStateLabel.setText('● 上传中')
        self.dmdDeviceInfoLabel.setText('正在重新上传…')

        def complete(_):
            try:
                network.show(self.paths['dmd'][index], values)
                self.render_frame('dmd', index)
                for suffix in (*TRANSFORM_SUFFIXES, *PANEL_FIELDS):
                    self.settings['dmd' + suffix] = values['dmd' + suffix]
                self.dmdStateLabel.setText('● 演示设备' if self.demo else '● 已连接')
                self.dmdDeviceInfoLabel.setText(f'缓存就绪 · {len(self.paths["dmd"])} 张')
                self.statusBar().showMessage('F4321 上传完成，当前帧已显示。')
            except Exception as exc:
                failed(str(exc))

        def failed(message):
            for suffix, value in zip(TRANSFORM_SUFFIXES, (previous.angle, previous.horizontal, previous.vertical)):
                control = getattr(self, 'dmd' + suffix)
                with QtCore.QSignalBlocker(control):
                    control.setValue(value) if suffix == 'RotationSpinBox' else control.setChecked(value)
            network.uploaded = False
            self.dmdStateLabel.setText('● 未就绪')
            self.dmdDeviceInfoLabel.setText('上传失败，请重连')
            self.statusBar().showMessage(message)
            if not self.closing:
                QtWidgets.QMessageBox.warning(self, 'F4321 上传失败', message)
            if self.closing:
                self.disconnect_devices()

        self.start_device_task(lambda cancel: network.reload(values, cancel), complete, failed)

    def sync_transform_values(self):
        values = read_values(self)
        self.transforms = {key: ImageTransform.from_settings(values, key)
                           for key in (*DISPLAY_KEYS, 'ccd')}

    def transform_editable(self, key):
        if self.automation_active or self.disconnecting or self.device_task is not None:
            return False
        if key in self.linked_displays or self.sync_capture_running():
            return False
        if key == 'ccd':
            return not (self.recording or self.recording_pending or
                        (self.camera is not None and not self.camera_ready))
        targets = ('slm1', 'slm2') if key in ('slm1', 'slm2') and self.synchronizeSlmsCheckBox.isChecked() else (key,)
        return not any(self.timers[target].isActive() for target in targets)

    def transform_changed(self, key, *_):
        self.guard(partial(self.apply_transform, key))

    def apply_transform(self, key):
        previous = self.transforms[key]
        values = read_values(self)
        transform = ImageTransform.from_settings(values, key)
        if transform == previous:
            return
        try:
            if not self.transform_editable(key):
                raise ValueError('请先暂停播放或停止录像，再调整图像方向。')
            if key == 'ccd':
                if self.camera is not None:
                    self.camera.submit('transform', transform)
            elif key in self.inputs.tests:
                self.inputs.restore_display(key, values)
            elif self.paths[key]:
                # Only desktop DMD sequences can mix dimensions. F4321 checks
                # the whole sequence when staging it for upload.
                if key == 'dmd' and not self.f4321EnabledCheckBox.isChecked():
                    display = self.frame_display(key)
                    for path in self.paths[key]:
                        with Image.open(path) as source:
                            size = transform.output_size(source.size)
                        if size[0] > display.width or size[1] > display.height:
                            raise ValueError(f'{path.name} 旋转后为 {size[0]}×{size[1]}，超过面板 {display.width}×{display.height}。')
                prepared, _ = self.inputs.prepare_index(key, self.indices[key], values)
                if key == 'dmd' and self.network_dmd() is not None:
                    self.reupload_dmd()
                    return
                if key in self.devices:
                    self.devices[key].show(self.paths[key][self.indices[key]], values)
                self.publish_frame(key, prepared)
            self.transforms[key] = transform
            if self.settings is not None:
                for suffix in TRANSFORM_SUFFIXES:
                    self.settings[key + suffix] = values[key + suffix]
            self.statusBar().showMessage(f'{key.upper()} 图像方向已应用：{transform.angle:g}°，先翻转后旋转。')
        except Exception:
            for suffix, value in zip(TRANSFORM_SUFFIXES, (previous.angle, previous.horizontal, previous.vertical)):
                control = getattr(self, key + suffix)
                with QtCore.QSignalBlocker(control):
                    if suffix == 'RotationSpinBox':
                        control.setValue(value)
                    else:
                        control.setChecked(value)
            raise

    def slm_capture_source(self):
        return (None, 'slm1', 'slm2')[self.slmCaptureSourceComboBox.currentIndex()]

    def capture_source(self):
        return 'dmd' if self.synchronizeDmdCcdCheckBox.isChecked() else self.slm_capture_source()

    def require_capture_sync_ready(self):
        source = self.capture_source()
        if not source or not self.device_enabled(source) or not self.device_enabled('ccd'):
            raise ValueError('同步采集需要同时启用图案来源和 CCD。')
        if (not self.connected or source not in self.devices or not self.camera_ready
                or not self.received_frames or self.disconnecting or self.device_task is not None):
            raise ValueError(f'{source.upper()} 同步采集需要先连接设备，并等待相机第一帧。')
        network = self.network_dmd()
        if source == 'dmd' and network is not None and not network.ready:
            raise ValueError('请等待 F4321 图像上传并确认就绪。')

    def capture_sync_changed(self, checked):
        if checked:
            with QtCore.QSignalBlocker(self.slmCaptureSourceComboBox):
                self.slmCaptureSourceComboBox.setCurrentIndex(0)
        self.cancel_sync_capture()
        self.update_actions()

    def slm_capture_sync_changed(self, *_):
        self.cancel_sync_capture()
        if self.slm_capture_source():
            self.synchronizeDmdCcdCheckBox.setChecked(False)
        self.update_actions()

    def sync_capture_running(self):
        source = self.capture_source()
        return self.sync_capture_request is not None or bool(source and any(
            self.timers[k].isActive() for k in (self.linked_displays or self.inputs.group(source))))

    def cancel_sync_capture(self):
        request, self.sync_capture_request = self.sync_capture_request, None
        if request is not None:
            request.cancelled.set()

    def on_sync_capture_finished(self, capture_id, success, message):
        request = self.sync_capture_request
        if request is None or request.metadata['capture_id'] != capture_id:
            return  # Ignore manual captures and late results from cancelled runs.
        self.sync_capture_request = None
        if success:
            self.ccdFramesReceivedLabel.setToolTip(f'最近同步采集：{request.path.name}')
            self.statusBar().showMessage(f'同步采集已保存 · {request.path.name}')
        else:
            self.pause(request.metadata['capture_master'])
            device = 'DMD' if request.metadata['capture_source'] == 'dmd' else 'SLM'
            self.on_camera_warning(f'{device} 同步采集已停止：{message}')
        self.update_actions()

    def apply_camera_parameters(self):
        if not self.camera_ready:
            raise ValueError('CCD 尚未连接。')
        self.camera.submit('parameters', self.ccdExposureSpinBox.value(), self.ccdGainSpinBox.value(),
                           self.ccdAutoExposureCheckBox.isChecked())

    def auto_exposure_clicked(self, checked):
        if not checked:
            # Copy both values before the user starts editing the manual pair.
            self.sync_auto_exposure_fields(include_focused=True)
        if self.camera_ready and not self.disconnecting and not self.automation_active:
            self.apply_camera_parameters()
            self.update_actions()

    def sync_auto_exposure_fields(self, include_focused=False):
        if self.camera_preview_packet is None or not self.camera_parameters.get('auto'):
            return
        metadata = self.camera_preview_packet[1]
        if not metadata.get('auto'):
            return
        for field, key in ((self.ccdExposureSpinBox, 'exposure'), (self.ccdGainSpinBox, 'gain')):
            value = metadata[key]
            if field.minimum() <= value <= field.maximum() and (include_focused or not field.hasFocus()):
                with QtCore.QSignalBlocker(field):
                    field.setValue(value)

    def queue_capture(self, filename, automatic=False, source='dmd', *, destination=None, overwrite=None):
        if not self.camera_ready:
            raise ValueError('CCD 尚未就绪。')
        settings = self.settings
        settle = self.slmCaptureSettleSpinBox.value() if automatic else 0
        submitted = time.monotonic()
        # At zero use one sensor exposure and at least one display refresh as a settling floor.
        if automatic and settle < .000001:
            settle = max(1/60,self.ccdExposureSpinBox.value()/1e6)
        after = submitted + settle
        deadline = after + max(5, camera_value(settings, 'TimeoutSpinBox', 500) / 1000,
                               3 * self.ccdExposureSpinBox.value() / 1e6 + 1)
        metadata = {'experiment': settings['sessionNameEdit'], 'demo': self.demo, 'automatic': automatic,
                    'display_files': {k: str(self.inputs.current_path(k)) for k in self.devices},
                    'test_patterns': {k: name for k, (name, _) in self.inputs.tests.items() if k in self.devices},
                    'display_transforms': {k: self.transforms[k].as_dict() for k in self.devices},
                    'panel_fill': {k: self.panel_fills[k] for k in self.devices if k in self.panel_fills},
                    'dmd_conversion': DmdImageOptions.from_settings(settings).as_dict(),
                    'dmd_backend': 'f4321' if settings.get('f4321EnabledCheckBox') else 'desktop'}
        if automatic:
            metadata.update(capture_source=source, capture_master=self.group_for(source)[0],
                            capture_id=uuid4().hex,
                            source_file=str(self.paths[source][self.indices[source]]),
                            discard_after_settle=1,
                            displays_submitted_monotonic=submitted, capture_after_monotonic=after, settle_seconds=settle)
            if self.batch_exposure:
                metadata['locked_exposure_us'] = self.batch_exposure[2]
        output = input_path(settings['outputDirectoryEdit']) / filename if destination is None else Path(destination)
        request = CaptureRequest(output, after,
                                 settings['overwriteCheckBox'] if overwrite is None else overwrite,
                                 settings['saveManifestCheckBox'], metadata, deadline,
                                 measurements=self.capture_export.snapshot())
        if automatic:
            if request.path.resolve() in self.capture_inputs:
                raise ValueError('采集文件与输入图像路径相同，请更换保存目录，避免覆盖相位图。')
            request.discard_frames = 1
            self.sync_capture_request = request
        self.camera.submit('capture', request)

    def capture_manual(self):
        name = 'frame_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8] + '.png'
        if self.capture_export.held:
            if self.capture_export.available():
                path = input_path(self.settings['outputDirectoryEdit']) / name
                self.capture_export.write_packet(path, False, self.settings, self.capture_export.held)
        elif not self.automation_active:
            self.queue_capture(name)

    def toggle_recording(self):
        if not self.camera_ready:
            raise ValueError('CCD 尚未就绪。')
        if self.recording:
            self.camera.submit('record_stop')
        else:
            path = input_path(self.settings['outputDirectoryEdit']) / ('ccd_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8] + '.avi')
            self.camera.submit('record_start', path, 20.0)
        self.recording_pending = True
        self.update_actions()

    def on_recording(self, active, path):
        self.recording, self.recording_pending = active, False
        if path:
            self.statusBar().showMessage(('正在录像：' if active else '录像已保存：') + path)
        self.update_actions()

    def on_capture(self, path):
        self.saved_frames += 1
        self.ccdFramesReceivedLabel.setText(f'已保存 {self.saved_frames} 帧')
        self.ccd_detail.update_capture_actions()
        self.statusBar().showMessage('已保存：' + path)

    def reset_preview_fps(self):
        self.preview_fps_timer.stop()
        self.preview_fps_started_at = None
        self.preview_fps_frames = 0
        self.ccdActiveAreaLabel.setText('预览 — FPS')
        self.ccdFrameInfoLabel.setText('采集 — FPS')

    def update_preview_fps(self):
        if self.preview_fps_started_at is None:
            return
        now = time.monotonic()
        elapsed = now - self.preview_fps_started_at
        if elapsed <= 0:
            return
        fps = self.preview_fps_frames / elapsed
        self.ccdActiveAreaLabel.setText(f'预览 {fps:.1f} FPS')
        self.ccd_detail.update_status()
        self.toupcam.update_fps()
        if self.ccdAutoExposureCheckBox.isChecked():
            self.sync_auto_exposure_fields()
        self.preview_fps_started_at = now
        self.preview_fps_frames = 0

    def poll_camera(self):
        if self.camera is None or self.disconnecting or self.toupcam.switching:
            return
        if hasattr(self.camera, 'take_latest_with_raw'):
            packet = self.camera.take_latest_with_raw()
        else:
            legacy = self.camera.take_latest()
            packet = None if legacy is None else (*legacy, legacy[0] if
                ImageTransform(**legacy[1].get('image_transform', {})).is_identity else None)
        if packet is None:
            return
        image, metadata, raw = packet
        if self.preview_contrast.isChecked() and raw is not None:
            sample = raw[::max(1,raw.shape[0]//180),::max(1,raw.shape[1]//240)]
            if sample.ndim==3:
                sample = sample[...,:3]
            low,high = np.percentile(sample,[1,99.9])
            if high>low:
                metadata = dict(metadata,preview_range=(float(low),float(high)))
        self.received_frames += 1
        self.camera_preview_packet = (image, metadata)
        if metadata.get('auto') and self.camera_parameters.get('auto'):
            self.camera_parameters.update(exposure=metadata['exposure'], gain=metadata['gain'])
        self.inputs.preview.update(self, raw, metadata)
        self.ccd_detail.receive(raw, metadata)
        if self.camera_parameters.get('auto') and time.monotonic() >= self.next_meter_region_check:
            self.camera.meter_region = self.ccd_detail.geometry_overlay.exposure_region()
            self.next_meter_region_check = time.monotonic() + .5
        self.refresh_preview('ccd')
        self.toupcam.acquisition_fps = metadata.get('acquisition_fps')
        self.preview_fps_frames += 1
        raw_shape = metadata.get('raw_shape', image.shape)
        self.ccdPanelInfoLabel.setText(f'采集 {raw_shape[1]} × {raw_shape[0]}' + self.inputs.preview.summary)
        self.ccdPanelInfoLabel.setToolTip(f'变换后图像：{image.shape[1]} × {image.shape[0]}' + self.inputs.preview.status)
        quality = self.inputs.exposure_hint(raw, metadata["exposure"], metadata)
        levels = f'曝光 {metadata["exposure"]:g} μs · 增益 {metadata["gain"]:g}'
        self.ccdFrameInfoLabel.setText(acquisition_fps_text(metadata) + '\n' + (quality or levels))
        self.ccdFrameInfoLabel.setToolTip(levels + '\n' + quality)
        self.ccdStateLabel.setText('● 演示图像源' if self.demo else '● 正在取帧')
        self.update_actions()

    def preview_image(self, key):
        if key in DISPLAY_KEYS and getattr(self, key + 'PreviewModeComboBox').currentIndex() == 0:
            return self.source_images.get(key, self.images[key])
        return self.images[key]

    def arrange_previews(self):
        # Size the four viewports from the grid, independently of the displayed images.
        layout = self.dmdPreviewLayout
        border = 2 * self.dmdPreviewLabel.frameWidth()
        # The layout's geometry may be invalid between successive pattern loads.
        card = self.dmdPreviewCard.contentsRect().size().boundedTo(self.ccdPreviewCard.contentsRect().size())
        margins = layout.contentsMargins()
        area = card - QtCore.QSize(margins.left() + margins.right() + layout.spacing()
                                  + self.dmdControlsWidget.width() + border,
                                  margins.top() + margins.bottom() + border)
        if area.isEmpty() or not self.previewPage.isVisible():
            return False
        wide = area.width() >= 390
        if area == getattr(self, '_preview_layout', None):
            return False
        self._preview_layout = area
        keys = (*DISPLAY_KEYS, 'ccd')
        for key in keys:
            info = getattr(self, key + 'InfoLayout')
            info.setDirection(QtWidgets.QBoxLayout.LeftToRight if wide else QtWidgets.QBoxLayout.TopToBottom)
        # Reserve the same caption space for all panels, including the idle CCD.
        captions = max(getattr(self, key + 'HeaderLayout').sizeHint().height()
                       + getattr(self, key + 'InfoLayout').sizeHint().height()
                       + 2 * getattr(self, key + 'ImageLayout').spacing() for key in keys)
        frame_height = max(self.dmdPreviewLabel.minimumHeight(), area.height() - captions + border)
        for key in keys:
            getattr(self, key + 'PreviewLabel').setMaximumSize(area.width()+border, frame_height)
            getattr(self, key + 'PreviewLayout').activate()
        return True

    def refresh_preview(self, key, *_):
        if key != 'ccd' and self.arrange_previews():
            key = None
        if key is None:
            for device in self.images:
                self.paint_preview(device)
        else:
            self.paint_preview(key)

    def paint_preview(self, key):
        if key == 'ccd' and self.camera_preview_packet is not None:
            if self.mainTabWidget.currentWidget() is not self.previewPage:
                return
            array, metadata = self.camera_preview_packet
            if self.ccdZoomComboBox.currentIndex() == 1:
                latest = self.ccd_detail.latest
                region = (self.ccd_detail.overview_image(self.ccdPreviewLabel.contentsRect().size())
                          if latest is not None and latest[1].get('frame_id') == metadata.get('frame_id') else None)
                if region is not None:
                    self.images['ccd'] = region
                    set_preview(self.ccdPreviewLabel,region,True)
                    self.ccdPreviewLabel.setToolTip('实时跟随第三页最后可见视野；第三页冻结不影响此处更新。')
                    return
                self.ccdPreviewLabel.setToolTip('尚无匹配的第三页视野，暂显示全图。请到第三页缩放或平移。')
            else:
                self.ccdPreviewLabel.setToolTip('完整实时画面；可选择“跟随第三页视野”查看局部。')
            # Only the overview is downsampled; captures and detail retain raw pixels.
            step = max(1, max(array.shape[:2]) // max(1, self.ccdPreviewLabel.width()*2))
            array = np.ascontiguousarray(array[::step, ::step])
            self.images['ccd'] = camera_qimage(array, metadata=metadata)
            dots = self.inputs.preview.dots
            if dots:
                # Raw pixel centres -> oriented camera frame -> overview.
                h, w = self.ccd_detail.latest[0].shape[:2]
                oh, ow = self.camera_preview_packet[0].shape[:2]
                transform = orientation_matrix(ImageTransform(**metadata.get('image_transform', {})))
                overview = self.images['ccd'].scaled(self.ccdPreviewLabel.contentsRect().size(), QtCore.Qt.KeepAspectRatio)
                pixmap = QtGui.QPixmap.fromImage(overview)
                painter = QtGui.QPainter(pixmap)
                painter.translate(pixmap.width()/2, pixmap.height()/2)
                painter.scale(pixmap.width()/ow, pixmap.height()/oh)
                painter.setTransform(transform, True)
                painter.translate(-w/2, -h/2)
                draw_dots(painter, dots, 3.)
                painter.end()
                self.ccdPreviewLabel.setPixmap(pixmap)
                return
        if key in self.images:
            set_preview(getattr(self, key + 'PreviewLabel'), self.preview_image(key),
                        key == 'ccd' or getattr(self, key + 'ZoomComboBox').currentIndex() == 0)

    def refresh_all_previews(self):
        self.refresh_preview(None)

    def page_changed(self, index):
        if self.mainTabWidget.widget(index) is self.previewPage:
            self.refresh_preview('ccd')
            self.resize_timer.start(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'resize_timer'):
            box = QtWidgets.QBoxLayout
            for key in (*DISPLAY_KEYS, 'ccd'):
                getattr(self, key + 'ControlsLayout').setSpacing(2 if event.size().height() < 700 else 6)
            required = self.captureOptionsLayout.minimumSize().width() + self.runButtonsLayout.minimumSize().width()
            self.previewToolbarLayout.setDirection(box.LeftToRight if self.width() >= required + 40 else box.TopToBottom)
            compact = self.width() < 1160
            if compact != (event.oldSize().width() < 1160) or not event.oldSize().isValid():
                for row, (position, section) in enumerate(self.device_sections):
                    self.deviceConfigurationGrid.removeWidget(section)
                    cell = (row, 0, 1, 2) if compact else position
                    self.deviceConfigurationGrid.addWidget(section, *cell, QtCore.Qt.AlignTop)
            self.resize_timer.start(50)

    def update_actions(self, *_):
        transferring = self.device_task is not None
        busy = self.connected or self.camera is not None or self.disconnecting or transferring or bool(self.devices)
        running = any(timer.isActive() for timer in self.timers.values())
        waiting = self.connected and self.settings and self.device_enabled('ccd', self.settings) and (not self.camera_ready or not self.received_frames)
        self.sessionFields.setEnabled(not busy and not self.automation_active)
        self.configurationScrollContents.setEnabled(not busy)
        self.loadConfigurationButton.setEnabled(not busy)
        self.enumerateDevicesButton.setEnabled(not busy)
        self.validateConfigurationButton.setEnabled(not busy)
        self.connectDevicesButton.setEnabled(not self.disconnecting)
        self.connectDevicesButton.setText('取消连接 / 上传' if transferring else '断开设备' if busy else '连接设备')
        self.connectionStateLabel.setText(('● 演示模式 · ' if self.demo else '● ') +
            ('断开中' if self.disconnecting else '连接 / 上传中' if transferring else '连接中' if waiting else '设备已连接' if self.connected else '设备未连接'))
        sync_capture = self.synchronizeDmdCcdCheckBox.isChecked()
        slm_source = self.slm_capture_source()
        capturing = self.sync_capture_running()
        network = self.network_dmd()
        network_ready = network is None or network.ready
        paired = self.synchronizeSlmsCheckBox.isChecked() and all(self.device_enabled(k) for k in ('slm1', 'slm2'))
        pair_ready = paired and bool(self.paths['slm1']) and self.pairs_match()
        playable = any(self.paths[k] and (k == 'dmd' or not paired or pair_ready) for k in self.devices)
        source_ready = (not slm_source or bool(self.paths[slm_source])) and (not sync_capture or bool(self.paths['dmd']))
        self.startAllButton.setEnabled(self.connected and playable and source_ready and network_ready
            and not (self.linked_displays or capturing or self.disconnecting or transferring)
            and not (waiting and (sync_capture or slm_source)))
        self.stopAllButton.setEnabled(running or self.recording or self.recording_pending or transferring or (network is not None and network.ready))
        self.synchronizeSlmsCheckBox.setEnabled(not (running or capturing or waiting or self.disconnecting or transferring)
            and (not busy or all(k in self.devices for k in ('slm1','slm2'))))
        self.synchronizeDmdCcdCheckBox.setEnabled(
            self.device_enabled('dmd') and self.device_enabled('ccd')
            and not running and not waiting and not self.disconnecting and not transferring)
        self.slmCaptureSourceComboBox.setEnabled(not running and not waiting and not self.disconnecting and not transferring)
        self.slmCaptureSettleSpinBox.setEnabled(bool(slm_source or sync_capture) and not running and not self.disconnecting and not transferring)
        for key in DISPLAY_KEYS:
            usable = bool(self.paths[key]) and self.device_enabled(key) and not self.disconnecting and not transferring
            if key in ('slm1', 'slm2') and paired:
                usable = usable and pair_ready
            if busy:
                capture_member = key == slm_source or (slm_source and key in ('slm1', 'slm2') and self.synchronizeSlmsCheckBox.isChecked())
                usable = usable and key in self.devices and not (((key == 'dmd' and sync_capture) or capture_member) and waiting)
            if key == 'dmd':
                usable = usable and network_ready
            for suffix in ('PlayButton', 'PreviousButton', 'NextButton', 'FrameSpinBox'):
                getattr(self, key + suffix).setEnabled(usable and key not in self.linked_displays and not (capturing and suffix == 'PlayButton'))
            getattr(self, key + 'PauseButton').setEnabled((running or (key == 'dmd' and network is not None and network_ready)) and usable)
        binary = self.dmdPixelModeComboBox.currentText() == '1 位二值'
        for key in DISPLAY_KEYS:
            editable = self.transform_editable(key)
            for suffix in PANEL_FIELDS:
                allow = not (key == 'dmd' and binary and suffix == 'FadeSpinBox')
                getattr(self, key + suffix).setEnabled(editable and allow)
        editable = not capturing and not self.disconnecting and not transferring and not self.toupcam.switching
        self.ccdDetailStreamGroupBox.setEnabled(self.camera_ready and not self.disconnecting and not self.automation_active)
        switchable = (editable and not self.recording and not self.recording_pending
                      and (bool(self.toupcam.geometry) or not self.demo))
        self.ccdDetailResolutionComboBox.setEnabled(switchable)
        self.ccdDetailFormatComboBox.setEnabled(switchable)
        self.ccdAutoExposureCheckBox.setEnabled(editable)
        self.ccdApplyParametersButton.setEnabled(self.camera_ready and editable and not self.ccdAutoExposureCheckBox.isChecked())
        self.ccdCaptureButton.setEnabled(self.camera_ready and self.received_frames > 0 and not self.disconnecting and not transferring)
        self.ccdRecordButton.setEnabled(self.camera_ready and self.received_frames > 0 and not self.recording_pending and not self.disconnecting and not transferring)
        self.ccdRecordButton.setText('正在处理…' if self.recording_pending else ('停止录像' if self.recording else '开始录像'))
        self.dmdIntervalSpinBox.setEnabled(not self.timers['dmd'].isActive() and not self.linked_displays)
        can_upload = network is not None and (network.demo or (network.controller is not None and network.controller.connected))
        self.dmdUploadButton.setEnabled(can_upload and not transferring and not self.disconnecting and not running)
        for key in (*DISPLAY_KEYS, 'ccd'):
            for suffix in TRANSFORM_SUFFIXES:
                getattr(self, key + suffix).setEnabled(self.transform_editable(key))
        calibrating = self.automation_active
        self.saveConfigurationButton.setEnabled(not calibrating)
        self.previewScrollContents.setEnabled(not calibrating)
        if calibrating:
            self.connectDevicesButton.setEnabled(self.connected or self.camera is not None)
            self.configurationScrollContents.setEnabled(False)
            for control in (self.startAllButton, self.synchronizeSlmsCheckBox,
                            self.slmCaptureSourceComboBox, self.slmCaptureSettleSpinBox,
                            self.synchronizeDmdCcdCheckBox, self.loadConfigurationButton,
                            self.enumerateDevicesButton, self.validateConfigurationButton):
                control.setEnabled(False)
            self.stopAllButton.setEnabled(True)
        if self.holography.active:
            self.stopAllButton.setEnabled(True)
        self.inputs.update_actions()
        if hasattr(self, 'ccd_detail'):
            self.ccd_detail.update_capture_actions()

    def closeEvent(self, event):
        if self.holography.active:
            self.closing = True
            self.holography.cancel()
            event.ignore()
            return
        if self.capture_export.job is not None:
            self.closing = True
            self.statusBar().showMessage('正在完成冻结帧保存，完成后关闭。')
            event.ignore()
            return
        if self.device_task is not None:
            self.closing = True
            self.device_task.requestInterruption()
            event.ignore()
            return
        if self.camera is not None:
            self.closing = True
            self.disconnect_devices()
            event.ignore()
            return
        self.disconnect_devices()
        if self.devices:
            self.closing = False
            event.ignore()
            return
        self.poll_timer.stop()
        # Pending offset/preview callbacks can still read the demo images after close.
        for timer in self.offset_timers.values():
            timer.stop()
        self.resize_timer.stop()
        self.ccd_detail.geometry_overlay.timer.stop()
        self.inputs.close()
        self.preview_fps_timer.stop()
        if self.demo_directory is not None:
            self.demo_directory.cleanup()
            self.demo_directory = None
        if self.holography.dialog is not None:
            self.holography.dialog.settings.preview_timer.stop()
            self.holography.dialog.close()
        event.accept()
