"""Qt-thread hardware bridge and restoration for automatic calibration."""
from datetime import datetime
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from PyQt5 import QtCore, QtWidgets

from ..calibration.config import CalibrationConfig, write_json
from ..calibration.bundle import load_bundle
from ..calibration.development import check_training, train_bundle
from ..calibration.patterns import save_gray
from ..calibration.runner import CalibrationRunner
from ..utils.camera_settings import camera_roi
from .configuration import read_values, write_configuration


from .holography_hardware import CaptureTask, HardwareBridge


class CalibrationTask(CaptureTask):
    def __init__(self, config, root, settings, training_only, parent, bundle_path=None):
        super().__init__(config, root, settings, parent)
        self.training_only = training_only
        self.bundle_path = bundle_path

    def run(self):
        try:
            if self.training_only:
                self.result = train_bundle(self.config, self.root, self.progress.emit, self.isInterruptionRequested)
            else:
                parameters = self.io('parameters', (
                    self.settings['ccdExposureSpinBox'], self.settings['ccdGainSpinBox'], False))
                if parameters.get('auto'):
                    raise RuntimeError('相机未进入固定曝光模式，不能开始标定。')
                runner = CalibrationRunner(self.config, self.root, self.settings, self.io,
                    self.progress.emit, self.isInterruptionRequested, bundle_path=self.bundle_path)
                self.result = runner.run()
        except Exception as exc:
            self.error = str(exc)
            if self.root.exists():
                write_json(self.root / 'task_status.json', {'status': 'cancelled' if self.isInterruptionRequested() else 'failed',
                                                           'reason': self.error})
        finally:
            if not self.training_only:
                try:
                    self.io('restore_parameters', (self.settings['ccdExposureSpinBox'],
                        self.settings['ccdGainSpinBox'], self.settings['ccdAutoExposureCheckBox']))
                except Exception as exc:
                    self.error += '；相机参数恢复未确认：' + str(exc)


class CalibrationController(HardwareBridge):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.config = CalibrationConfig.defaults()
        self.output = Path.cwd() / 'output' / 'calibration'
        self.dialog = self.task = None
        self.pending = None
        self.disconnect_after = False
        self.directory = None
        self.original = None
        self.bundle_path = None

    @property
    def active(self):
        return self.task is not None or self.pending is not None

    def open(self):
        from .calibration_dialog import CalibrationDialog
        if self.dialog is None:
            self.dialog = CalibrationDialog(self)
        self.dialog.present()

    def start(self, config, output, training_only, bundle_path=None):
        if getattr(self.window, 'holography', None) is not None and self.window.holography.hardware_active:
            raise ValueError('请先完成全息实拍任务，再启动光路自动标定。')
        if self.active:
            raise ValueError('标定任务正在运行。')
        window = self.window
        config.validate()
        # Imported bundles do not import torch or touch the training model.
        # Validate before changing illumination or connecting any hardware.
        if not training_only and bundle_path is not None:
            bundle = load_bundle(bundle_path)
            bundle.check_config(config)
            if any(item['simulation_score'] < config.minimum_score for item in bundle.manifest['patterns']):
                raise ValueError('标定包的模拟分数未达到当前阈值，请在开发环境改善训练后重新导入。')
        else:
            check_training(config)
        self.config, self.output = config, output
        if not training_only:
            if window.demo:
                raise ValueError('demo 相机是棋盘格合成画面，不能用于实物标定；请以真实设备模式运行。')
            if window.f4321EnabledCheckBox.isChecked():
                raise ValueError('当前标定流程适用于普通 DMD，请切换到显示器输出 DMD。')
            if window.device_task is not None or window.disconnecting:
                raise ValueError('请等待设备操作完成。')
            for key in ('dmd', 'slm1', 'slm2', 'ccd'):
                if not window.device_enabled(key):
                    raise ValueError('自动标定需要同时启用普通 DMD、SLM1、SLM2 和相机。')
            if camera_roi(read_values(window)):
                raise ValueError('首轮标定需要完整相机画面，请关闭 ROI 并重新连接。')
            if not window.connected:
                # No demo checkerboards or user's phase files are needed to connect.
                references = output / ('references_' + uuid4().hex[:8])
                for key in ('dmd', 'slm1', 'slm2'):
                    shape = (config.dmd_height, config.dmd_width) if key == 'dmd' else config.slm_shape(key)
                    path = save_gray(references / key / 'reference.png', np.zeros(shape, np.uint8))
                    getattr(window, key + 'InputPathEdit').setText(str(path))
                self.dialog.set_running(True)
                try:
                    window.connect_devices()
                    self.pending = (config, output, training_only, bundle_path)
                except Exception:
                    self.pending = None
                    self.dialog.set_running(False)
                    raise
                window.update_actions()
                return
            if not window.camera_ready:
                raise ValueError('相机尚未就绪。')
            if set(('dmd', 'slm1', 'slm2')) - set(window.devices):
                raise ValueError('三路调制器必须连接成功。')
        self._launch(config, output, training_only, bundle_path)

    def camera_ready(self):
        if self.pending is not None:
            args, self.pending = self.pending, None
            try:
                self._launch(*args)
            except Exception as exc:
                self.dialog.set_running(False)
                self.progress(str(exc))
                QtWidgets.QMessageBox.warning(self.window, '标定参数不匹配', str(exc))

    def _launch(self, config, output, training_only, bundle_path=None):
        window = self.window
        if not training_only:
            parameters = getattr(window, 'camera_parameters', {})
            geometry = parameters.get('geometry')
            if geometry:
                if (geometry['resolution_index'] != 0 or geometry['hardware_binning'] != 1
                        or geometry['software_binning'] != 1):
                    raise ValueError('ToupTek 自动标定暂按原生采样验证：请选择最大分辨率、关闭硬件与软件 Binning。其他模式可正常预览与保存。')
                pitch = parameters['camera'].get('pixel_size_um', [])
                if len(pitch) == 2 and any(abs(config.camera_pitch_um - value) > .001 for value in pitch):
                    raise ValueError(f'标定相机像元为 {config.camera_pitch_um:g} μm，SDK 返回 {pitch} μm；请核对标定参数和相位包。')
        window.stop_device_activity()
        self.original = read_values(window)
        settings = dict(self.original)
        if not training_only:
            settings['slm1BackgroundSpinBox'] = 0
        self.directory = tempfile.TemporaryDirectory(prefix='optical_calibration_')
        root = output / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
        self.task = CalibrationTask(config, root, settings, training_only, self, bundle_path=bundle_path)
        self.task.requested.connect(self.dispatch)
        self.task.progress.connect(self.progress)
        self.task.finished.connect(self.finished)
        self.dialog.set_running(True)
        self.progress('开始。结果目录：' + str(root))
        self.task.start()
        window.update_actions()

    def progress(self, message):
        self.window.statusBar().showMessage(message)
        if self.dialog is not None:
            self.dialog.log.appendPlainText(message)

    def cancel(self):
        self.pending = None
        if self.task is not None:
            self.task.requestInterruption()
        elif self.dialog:
            self.dialog.set_running(False)
        if self.window.camera is not None:
            self.window.camera.submit('cancel_calibration')

    def finished(self):
        task = self.task
        if task is None:
            return
        success = bool(task.result) and not task.error and not task.isInterruptionRequested()
        try:
            if not task.training_only:
                values = task.result['applied_settings'] if success else self.original
                try:
                    self.restore(values)
                except Exception as exc:
                    success = False
                    task.error = '应用结果失败：' + str(exc)
                    self.restore(self.original)
                if task.result and not success:
                    task.result.update(status='not_applied', reason=task.error or '已取消')
                    write_json(task.root / 'calibration.json', task.result)
                    write_json(task.root / 'report.json', task.result)
        except Exception as exc:
            success = False
            task.error += '；恢复设备状态失败：' + str(exc)
        finally:
            if task.result and not task.training_only:
                task.result['previous_gui_settings'] = self.original
                if not success:
                    task.result.update(status='not_applied', reason=task.error or '已取消')
                try:
                    write_json(task.root / 'calibration.json', task.result)
                    write_json(task.root / 'report.json', task.result)
                    if success:
                        saved = read_values(self.window)
                        for key in ('ccdExposureSpinBox', 'ccdGainSpinBox', 'ccdAutoExposureCheckBox'):
                            saved[key] = self.original[key]
                        write_configuration(task.root / 'gui_configuration.json', saved)
                except OSError as exc:
                    success = False
                    task.error += '；保存应用结果失败：' + str(exc)
            self.task = None
            task.deleteLater()
            if self.directory is not None:
                try:
                    self.directory.cleanup()
                except OSError:
                    pass
                self.directory = None
            self.dialog.set_running(False)
            self.dialog.progress.setValue(1 if success else 0)
            self.window.update_actions()
        if success:
            self.progress(('相位图训练完成；尚未验证真实硬件。' if task.training_only else
                           '自动标定通过：参数已应用；相机视野外区域未验证。') + '\n' + str(task.root))
        else:
            self.progress('未完成：' + (task.error or '已取消') + '\n记录目录：' + str(task.root))
        if self.disconnect_after or self.window.closing:
            self.disconnect_after = False
            self.window.disconnect_devices()
            if self.window.closing and self.window.camera is None:
                self.window.close()
