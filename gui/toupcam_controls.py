"""ToupTek selection and capability display; acquisition lives in the worker."""
from functools import partial

from PyQt5 import QtCore, QtWidgets

from ..devices.toupcam_camera import sdk
from ..utils.camera_settings import camera_prefix, camera_value
from .configuration import input_path, read_values


class ToupControls(QtCore.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = w = window
        self.devices = []
        self.geometry = None
        self.acquisition_fps = None
        self.switching = False
        w.toupcamDeviceComboBox.setItemData(0, '')
        w.toupcamResolutionComboBox.setItemData(0, '')
        w.ccdEnabledCheckBox.toggled.connect(partial(self.select, 'ccd'))
        w.toupcamEnabledCheckBox.toggled.connect(partial(self.select, 'toupcam'))
        w.toupcamDeviceComboBox.currentIndexChanged.connect(self.device_changed)
        w.toupcamEnumerateButton.clicked.connect(lambda: self.enumerate())
        w.toupcamDllPathEditBrowseButton.clicked.connect(lambda: w.browse('toupcamDllPathEdit'))
        w.toupcamDllPathEdit.textEdited.connect(self.invalidate_devices)
        for control in (w.ccdPreviewRateSpinBox, w.toupcamPreviewRateSpinBox):
            control.valueChanged.connect(self.update_interval)
        w.ccdDetailPreviewRateSpinBox.valueChanged.connect(self.change_rate)
        w.ccdDetailResolutionComboBox.activated.connect(self.change_stream)
        w.ccdDetailFormatComboBox.activated.connect(self.change_stream)

    def change_rate(self, rate):
        w = self.window
        key = camera_prefix(w.settings) + 'PreviewRateSpinBox'
        getattr(w, key).setValue(rate)
        w.settings[key] = rate

    def sync_stream(self):
        w = self.window
        prefix = camera_prefix(w.settings or {})
        fmt = getattr(w, prefix + 'FormatComboBox')
        w.ccdDetailFormatComboBox.setModel(fmt.model())
        w.ccdDetailFormatComboBox.setCurrentIndex(fmt.currentIndex())
        resolution = w.ccdDetailResolutionComboBox
        resolution.clear()
        resolution.setVisible(bool(self.geometry))
        w.ccdDetailResolutionLabel.setVisible(bool(self.geometry))
        if self.geometry:
            for width, height in w.camera_parameters['camera']['resolutions']:
                resolution.addItem(f'{width} × {height}', f'{width}x{height}')
            resolution.setCurrentIndex(self.geometry['resolution_index'])
        with QtCore.QSignalBlocker(w.ccdDetailPreviewRateSpinBox):
            w.ccdDetailPreviewRateSpinBox.setValue(getattr(w, prefix + 'PreviewRateSpinBox').value())

    def change_stream(self, *_):
        w = self.window
        if not w.camera_ready or not self.sender().isEnabled():
            self.sync_stream()
            return
        key = camera_prefix(w.settings) + 'FormatComboBox'
        values = {key: w.ccdDetailFormatComboBox.currentText()}
        if self.geometry:
            values['toupcamResolutionComboBox'] = w.ccdDetailResolutionComboBox.currentData()
        changes = {k: v for k, v in values.items() if v != w.settings[k]}
        if not changes:
            return
        self.switching = True
        w.camera_ready = False
        w.ccdDetailStateLabel.setText('● 正在切换相机输出…')
        w.update_actions()
        w.camera.submit('stream', changes)

    def stream_changed(self, changes, parameters, error):
        w = self.window
        self.switching = False
        if w.disconnecting or w.camera is None:
            return
        w.camera_ready = True
        w.settings.update(changes)
        for key, value in changes.items():
            if key.endswith('FormatComboBox'):
                getattr(w, key).setCurrentText(value)
        w.on_camera_parameters(parameters)
        self.ready(parameters)
        if changes:
            w.received_frames = w.preview_fps_frames = 0
            w.camera_preview_packet = self.acquisition_fps = None
            w.inputs.preview.reset()
            w.inputs.quality_time = 0.
            w.ccdPreviewLabel.clear()
            resized = 'toupcamResolutionComboBox' in changes
            if resized:
                w.ccd_detail.start_session(parameters.get('camera', {}), w.settings)
                w.holography.pending_alignment = None
            else:
                # A bit-depth change preserves pixel coordinates, zoom and annotations.
                w.ccd_detail.latest = w.ccd_detail.displayed = None
                w.ccdDetailFreezeButton.setChecked(False)
                w.ccd_detail.update_actions()
            w.ccdDetailStateLabel.setText('● 等待新画面')
            dialog = w.holography.dialog
            if dialog is not None:
                dialog.sync_camera_levels(parameters)
                if resized:
                    dialog.clear_geometry_search_roi()
                    dialog.lut_panel.clear_roi()
        else:
            w.ccd_detail.update_status()
        w.update_actions()
        w.statusBar().showMessage(error or '已切换 CCD 输出。', 10000)

    def select(self, prefix, checked):
        w = self.window
        if checked:
            other = w.ccdEnabledCheckBox if prefix == 'toupcam' else w.toupcamEnabledCheckBox
            with QtCore.QSignalBlocker(other):
                other.setChecked(False)
        self.update_interval()
        w.update_actions()

    def update_interval(self, *_):
        w = self.window
        rate_hz = camera_value(read_values(w), 'PreviewRateSpinBox', 60)
        w.poll_timer.setInterval(round(1000 / rate_hz))

    def invalidate_devices(self, *_):
        self.devices = []
        w = self.window
        with QtCore.QSignalBlocker(w.toupcamDeviceComboBox):
            w.toupcamDeviceComboBox.clear()
            w.toupcamDeviceComboBox.addItem('未枚举 · 单台相机可自动选择', '')
        self.device_changed()

    def enumerate(self, lines=None):
        w = self.window
        if w.connected or w.camera is not None or w.device_task is not None:
            return
        if w.demo:
            self.show_devices([], ['演示模式：使用合成帧，不枚举真实 ToupTek SDK。'])
            return
        path = input_path(w.toupcamDllPathEdit.text())
        w.statusBar().showMessage('正在枚举 ToupTek 相机…')
        w.start_device_task(lambda cancel: sdk.enumerate_devices(path),
            lambda devices: self.show_devices(devices, lines),
            lambda error: QtWidgets.QMessageBox.warning(w, 'ToupTek 枚举失败', error))

    def show_devices(self, devices, lines=None):
        w = self.window
        self.devices = devices
        selected = w.toupcamDeviceComboBox.currentData()
        with QtCore.QSignalBlocker(w.toupcamDeviceComboBox):
            w.toupcamDeviceComboBox.clear()
            if not devices:
                w.toupcamDeviceComboBox.addItem('未发现相机 · 检查 USB / 电源 / 驱动', '')
            for d in devices:
                w.toupcamDeviceComboBox.addItem(f'{d["friendly_name"] or d["model"]} · {d["id"]}', d['id'])
            index = w.toupcamDeviceComboBox.findData(selected)
            if index >= 0:
                w.toupcamDeviceComboBox.setCurrentIndex(index)
        self.device_changed()
        messages = list(lines or []) + [f'ToupTek：{len(devices)} 个设备']
        for d in devices:
            messages.append(f'{d["friendly_name"]} / 型号：{d["model"]} / ID：{d["id"]}')
        QtWidgets.QMessageBox.information(w, '设备枚举', '\n'.join(messages))

    def device_changed(self, *_):
        w = self.window
        d = next((d for d in self.devices if d['id'] == w.toupcamDeviceComboBox.currentData()), None)
        selected = w.toupcamResolutionComboBox.currentData()
        with QtCore.QSignalBlocker(w.toupcamResolutionComboBox):
            w.toupcamResolutionComboBox.clear()
            w.toupcamResolutionComboBox.addItem('最大分辨率（连接时读取）', '')
            if d:
                for width, height in d['resolutions']:
                    w.toupcamResolutionComboBox.addItem(f'{width} × {height}', f'{width}x{height}')
                index = w.toupcamResolutionComboBox.findData(selected)
                if index >= 0:
                    w.toupcamResolutionComboBox.setCurrentIndex(index)
        if d:
            px, py = d['pixel_size_um']
            mode = '单色' if d['flags'] & sdk.MONO else '彩色（当前不支持）'
            w.toupcamIdentityLabel.setText(f'型号：{d["model"]} · {mode}\n像元 {px:g} × {py:g} μm · 序列号连接后读取')
        else:
            w.toupcamIdentityLabel.setText('型号 / 序列号 / 像元：待连接读取')

    def ready(self, parameters):
        w = self.window
        identity = parameters.get('camera', {})
        self.geometry = parameters.get('geometry')
        self.sync_stream()
        if not self.geometry:
            return
        px, py = identity['pixel_size_um']
        self.devices = [identity]
        with QtCore.QSignalBlocker(w.toupcamDeviceComboBox):
            w.toupcamDeviceComboBox.clear()
            w.toupcamDeviceComboBox.addItem(identity['friendly_name'] or identity['model'], identity['id'])
        self.device_changed()
        w.toupcamIdentityLabel.setText(f'型号：{identity["model"]}\n序列号：{identity["serial"]} · 像元 {px:g} × {py:g} μm')
        index = self.geometry['resolution_index']
        if index < len(identity['resolutions']):
            value = '%dx%d' % tuple(identity['resolutions'][index])
            w.toupcamResolutionComboBox.setCurrentIndex(w.toupcamResolutionComboBox.findData(value))
            if w.settings is not None:
                w.settings['toupcamResolutionComboBox'] = value
        w.toupcamOutputInfoLabel.setText(f'实际采集 {self.geometry["raw_size"][0]} × {self.geometry["raw_size"][1]} px\n有效位深 {self.geometry["effective_bits"]} bit · 等待第一帧')

    def update_fps(self):
        if self.geometry:
            width, height = self.geometry['raw_size']
            fps = '—' if self.acquisition_fps is None else f'{self.acquisition_fps:.1f}'
            self.window.toupcamOutputInfoLabel.setText(
                f'{width} × {height} px · 有效位深 {self.geometry["effective_bits"]} bit\n'
                f'采集 {fps} FPS · {self.window.ccdActiveAreaLabel.text()}')

    def disconnected(self):
        self.switching = False
        self.geometry = self.acquisition_fps = None
        self.window.toupcamOutputInfoLabel.setText('未连接 · 实际输出尺寸 / 帧率待读取')
