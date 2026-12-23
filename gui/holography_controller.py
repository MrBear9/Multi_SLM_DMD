"""External-process orchestration; hardware remains owned by the main GUI."""
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from PIL import Image
from PyQt5 import QtCore

from ..holography.config import HolographyConfig
from .dmd_imaging import DmdImagingTask
from .holography_hardware import HardwareBridge, CaptureTask
from .configuration import read_values
from ..holography.direct_plan import phase_shape


class HolographyCaptureTask(CaptureTask):
    def monitor_focus(self):
        from ..holography.focus_scan import focus_changed
        from ..holography.geometry_exposure import verify_locked_exposure
        report = self.payload['report']
        xy = np.asarray(self.payload['centers'], dtype=float)
        background = np.load(self.root/'captures'/'focus_background'/'raw.npy', allow_pickle=False)
        # No SDK parameter changes, SLM uploads or disk writes while holding.
        watch = replace(self.config, settle_seconds=.12, discard_frames=0)
        changed = 0
        while not self.isInterruptionRequested() and changed < 2:
            raw, metadata, _ = self.io('capture', watch)
            frame = metadata[0]
            if frame.get('auto'):
                raise ValueError('聚焦监测期间相机没有保持固定曝光。')
            verify_locked_exposure(report['exposure_us'], frame.get('exposure', report['exposure_us']))
            moved = frame.get('saturated_fraction', 0.) >= .001 or focus_changed(
                raw, background, xy, self.payload['white'], report['reference_score'])
            changed = changed+1 if moved else 0
        return {}

    def run(self):
        try:
            if self.payload.get('type') == 'focus_hold':
                self.result = self.monitor_focus()
                return
            # Read back SDK state, fail if auto exposure is still enabled.
            parameters = self.io('parameters', (self.settings['ccdExposureSpinBox'], self.settings['ccdGainSpinBox'], False))
            if parameters.get('auto'):
                raise ValueError('相机没有进入固定曝光。')
            self.io('display', (self.payload['paths'], self.settings))
            image, metadata, _ = self.io('capture', self.config)
            path = Path(self.payload['capture_path'])
            np.save(path, image)
            path.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
            for frame in metadata:
                if frame.get('auto') or abs(frame.get('exposure',parameters['exposure'])-parameters['exposure'])>max(1.,parameters['exposure']*.01):
                    raise ValueError('采集帧曝光尚未稳定或自动曝光仍开启；原始帧已保存，请重试。')
                if abs(frame.get('gain',parameters.get('gain',1.))-parameters.get('gain',1.))>.01:
                    raise ValueError('采集帧增益与固定设置不同；原始帧已保存。')
            self.result = {'path': str(path), 'exposure_us':parameters.get('exposure')}
            if metadata:
                self.result['effective_bits'] = metadata[0].get('effective_bits')
                self.result['saturated_fraction'] = max(m.get('saturated_fraction',0.) for m in metadata)
        except Exception as exc:
            self.error = str(exc)


class HolographyController(QtCore.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.dialog = None
        self.process = None
        self.capture_task = None
        self.bridge = HardwareBridge(window)
        self.root = self.result_path = None
        self.config = None
        self.original = None
        self.buffer = b''
        self.stopping = self.disconnect_after = False
        self.process_done = False
        self.exit_code = None
        self.worker_error = ''
        self.received_result = False
        self.geometry_result = None
        self.alignment_result = self.pending_alignment = None
        self.point_selection = None
        self.focus_only = False

    @property
    def active(self):
        return self.process is not None or self.capture_task is not None

    @property
    def hardware_active(self):
        return self.active and (self.focus_only or self.config is not None and self.config.live)

    def ensure_dialog(self):
        from .holography_window import HolographyWindow
        if self.dialog is None:
            self.dialog = HolographyWindow(self)
        return self.dialog

    def phase_test_config(self, key, probe):
        if key not in ('slm1','slm2'):
            raise ValueError('全息探测相位仅用于 SLM。')
        # Read current edits, including unsaved parameters, without changing the
        # selected mode/operation or requiring a target image and training Python.
        return replace(self.ensure_dialog().values(), mode=key, geometry_probe=probe)

    def array_test_config(self, key, count, method):
        from ..holography.geometry_limits import probe_scale
        settings = self.ensure_dialog().values()
        # Only complete alignment needs a common span across both panels.
        if settings.operation == 'alignment':
            probe = replace(settings, mode='dual').resolve_target_size().alignment_probe(key)
        else:
            probe = replace(settings, mode=key).resolve_target_size()
            scale = probe_scale([probe])
            probe.target_width_um *= scale
            probe.target_height_um *= scale
        pitch = (settings.propagation_pitch(key) if key in settings.active_slms
                 else getattr(settings, key+'_pitch_um'))
        # Serialize only inputs that can affect this phase. Changing camera
        # exposure or fitting options must not invalidate the optimized cache.
        layer = {key+'_'+k:getattr(probe,key+'_'+k)
                 for k in ('width','height','distance_mm','pitch_um','lut_source')}
        return HolographyConfig(mode=key, operation='array_test', array_count=count, array_mode=method,
            wavelength_nm=probe.wavelength_nm, gray_inverted=probe.gray_inverted,
            lut_profiles={key:probe.lut_profiles[key]} if key in probe.lut_profiles else {},
            target_width_um=probe.target_width_um, target_height_um=probe.target_height_um,
            sampling_um=pitch, grid_margin=settings.grid_margin, grid_limit=settings.grid_limit,
            auto_grid_size=True, steps=settings.steps, learning_rate=settings.learning_rate, **layer)

    def open(self):
        self.ensure_dialog().present()

    def log(self, message):
        if self.dialog is not None:
            self.dialog.log.appendPlainText(message)

    def hardware_settings(self):
        w = self.window
        w.stop_device_activity()
        settings = read_values(w)
        # Preserve SDK precision instead of rewriting rounded UI values.
        settings.update(ccdExposureSpinBox=w.camera_parameters['exposure'],
                        ccdGainSpinBox=w.camera_parameters['gain'],
                        ccdAutoExposureCheckBox=w.camera_parameters.get('auto', False))
        return settings

    def start_imaging(self):
        from ..holography.acquisition import sync_levels
        from ..holography.dmd_imaging import focal_length
        w = self.window
        w.inputs.check_idle()
        if self.active:
            raise ValueError('请先完成当前全息任务。')
        if w.network_dmd() is not None or not {'dmd', 'slm2'} <= w.devices.keys():
            raise ValueError('辅助成像需要普通显示器 DMD 和 SLM2。')
        if w.demo or not w.camera_ready or w.camera is None or not w.camera.isRunning():
            raise ValueError('请连接真实 CCD 并等待采集就绪。')
        ui = self.ensure_dialog()
        # Borrow only camera and panel settings. No worker job or calibration result.
        c = replace(ui.values(), mode='slm2', operation='geometry', geometry_method='probes',
                    geometry_search_roi={}, average_frames=1)
        packet = w.camera_preview_packet
        sync_levels(c, w.camera_parameters, packet[0] if packet else None)
        nominal = focal_length(c)
        dmd = w.devices['dmd'].display
        if not (64 <= c.align_dmd_width <= dmd.width and 64 <= c.align_dmd_height <= dmd.height):
            raise ValueError('DMD 参考区域尺寸无效或超出面板。')
        c.discard_frames = 0 if w.camera_parameters.get('camera', {}).get('vendor') == 'ToupTek' else min(1, c.discard_frames)
        c.settle_seconds = min(.1, c.settle_seconds)
        if not (c.geometry_auto_exposure and w.camera_parameters.get('exposure_range')):
            self.validate_exposure(c.exposure_for(w.camera_parameters['exposure']))
        settings = self.hardware_settings()
        self.bridge.directory = tempfile.TemporaryDirectory(prefix='dmd_imaging_')
        task = DmdImagingTask(c, Path(self.bridge.directory.name), settings, w.camera_parameters.copy(), self)
        self.capture_task = self.bridge.task = task
        self.focus_only, self.stopping = True, False
        ui.hide()
        panel = w.ccd_detail.focus
        panel.begin_imaging(c, nominal)
        task.requested.connect(self.bridge.dispatch)
        task.progress.connect(panel.display)
        task.finished.connect(self.finish_imaging)
        w.update_actions()
        task.start()

    def finish_imaging(self):
        task = self.capture_task
        if not isinstance(task, DmdImagingTask) or (not self.stopping and self.sender() is not task):
            return
        panel = self.window.ccd_detail.focus
        if not self.stopping and task.result is not None:
            f, warning = task.result
            panel.display(f'保持焦距 {f:.3f} mm' + ('  ·  '+warning if warning else ''),
                          '#ffcd75' if warning else '#63f7a5')
            # Keep the display reservation, without a polling thread, until exit.
            return
        self.capture_task = self.bridge.task = None
        self.focus_only = False
        error = self.restore_hardware(task.settings)
        if not self.stopping or error:
            panel.display(error or task.error, '#ffb190', 26)
            panel.exit.setEnabled(True)
        else:
            panel.hide()
        task.deleteLater()
        self.finish_devices()

    def start(self, operation=None, *, array_count=None, focus_key=None):
        if self.active:
            raise ValueError('请先完成当前全息任务。')
        w, ui = self.window, self.ensure_dialog()
        if w.camera_ready:
            packet = w.camera_preview_packet
            ui.sync_camera_levels(w.camera_parameters, packet[0] if packet else None)
        config = ui.values().resolve_target_size()
        if focus_key:
            config = config.focus_probe(focus_key)
            # ToupTek already flushes its queue and drops the in-flight frame after settling.
            if w.camera_parameters.get('camera', {}).get('vendor') == 'ToupTek':
                config.discard_frames = 0
            operation = 'dot_array'
        if operation == 'dot_array':
            if array_count is not None:
                config.array_count = array_count
            config.geometry_method = 'dot_array'
            operation = 'geometry'
        if operation == 'lut':
            config.operation = 'lut'
            config.geometry_profile = {}
            config.magnification_source = 'manual'
        if operation in ('geometry', 'registration') or config.operation == 'alignment':
            config.operation = operation or config.operation
            config.geometry_profile = {}
            config.magnification_source = 'manual'
        if config.live:
            limits = w.camera_parameters.get('exposure_range')
            if config.operation in ('geometry','alignment') and config.geometry_auto_exposure and not limits:
                config.geometry_auto_exposure = False
                self.log('相机未提供曝光范围，使用固定曝光。')
            if config.prepares_exposure and config.stage_exposure_enabled and limits:
                config.geometry_exposure_us = float(np.clip(config.geometry_exposure_us, *limits[:2]))
        if config.operation == 'geometry':
            from ..holography.geometry_limits import validate_probe_bandwidth
            if config.geometry_method=='dot_array':
                from ..holography.sparse import prepare_probe
                for probe in config.calibration_probes():
                    prepare_probe(probe, shifted=bool(config.array_count and not focus_key))
            elif config.geometry_method=='probes':
                validate_probe_bandwidth(config)
            else:
                from ..holography.checkerboard import board
                board(config)
        if config.operation in ('geometry','alignment') and config.geometry_search_roi:
            from ..holography.spot_detection import search_rect
            hardware=self.hardware_signature()
            size=hardware.get('camera',{}).get('geometry',{}).get('raw_size',[])
            if len(size)!=2:
                raise ValueError('请连接相机并重新读取第三页定位搜索 ROI。')
            search_rect(config.geometry_search_roi,size[::-1],hardware)
        if config.operation == 'feedback' and config.seed_result and config.mode != 'dual':
            key = config.mode
            for axis in ('height','width'):
                setattr(config,key+'_controls_'+axis,getattr(config,key+'_'+axis))
        if config.operation in ('direct', 'lut', 'registration', 'alignment') or (config.operation=='geometry' and config.geometry_method!='probes'):
            config.validate()
        else:
            config.fit_grid().validate()
        ui.grid_width.setValue(config.grid_width)
        ui.grid_height.setValue(config.grid_height)
        python = Path(ui.pythonPath.text().strip())
        worker = Path(ui.workerPath.text().strip())
        if not python.is_file() or not worker.is_file():
            raise ValueError('请选择外部开发环境的 Python 和 tools/holography/worker.py。')
        if config.target and (config.target_kind == 'file' or config.operation == 'direct'):
            config.target = str(Path(config.target).resolve())
        if config.model_path:
            config.model_path = str(Path(config.model_path).resolve())
        if config.seed_result:
            config.seed_result = str(Path(config.seed_result).resolve())
        if config.live:
            if w.demo:
                raise ValueError('演示相机不能进行真实回环或模型标定；可以使用离线全息生成。')
            if not w.camera_ready or w.camera is None or not w.camera.isRunning():
                raise ValueError('请先连接相机并等待采集就绪。')
            if w.disconnecting or w.device_task is not None:
                raise ValueError('请等待设备操作完成。')
            if set(config.active_slms)-set(w.devices):
                raise ValueError('请连接所选 SLM；单层模式不要求另一片连接。')
            # Calibration and focus captures explicitly lock the saved preview
            # settings (or the task's own exposure) before displaying a pattern.
            if (w.camera_parameters.get('auto', True) and not config.stage_exposure_enabled
                    and config.operation not in ('geometry', 'alignment', 'lut')):
                raise ValueError('请在主界面取消勾选自动曝光。')
            self.validate_exposure(config.exposure_for(w.camera_parameters['exposure']))
            if w.network_dmd() is not None:
                raise ValueError('首版全息回环请使用固定照明或普通 DMD，暂不管理 F4321。')
            if config.operation == 'alignment':
                if 'dmd' not in w.devices:
                    raise ValueError('完整对准需要连接显示器输出 DMD、两片 SLM 和相机。')
                display = w.devices['dmd'].display
                if config.align_dmd_width > display.width or config.align_dmd_height > display.height:
                    raise ValueError('DMD 参考区域超过面板尺寸。')
            for key in config.active_slms:
                display = w.devices[key].display
                h, width = config.shape(key)
                if config.operation == 'alignment' or (config.operation == 'geometry' and config.geometry_method == 'dot_array'):
                    h, width = config.array_shape(key)
                if h > display.height or width > display.width:
                    raise ValueError(key+' 有效相位尺寸超过当前面板。')
            if config.operation == 'lut':
                from ..holography.spot_detection import search_rect
                hardware = self.hardware_signature()
                size = hardware.get('camera',{}).get('geometry',{}).get('raw_size',[])
                if len(size)!=2:raise ValueError('请等待相机原始帧，并重新读取 LUT 条纹 ROI。')
                search_rect(config.lut_roi,size[::-1],hardware)
            if config.geometry_profile:
                from ..holography.geometry import validate_profile
                validate_profile(config.geometry_profile, config, hardware=self.hardware_signature())
        self.original = self.hardware_settings() if config.live else None
        root = Path(ui.outputPath.text().strip()).resolve() / (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6])
        root.mkdir(parents=True, exist_ok=False)
        self.root = root
        hardware = self.hardware_signature(config.exposure_for(self.original['ccdExposureSpinBox'])) if config.live else None
        job = {'config': asdict(config), 'output': str(root), 'hardware': hardware}
        if focus_key:
            job['focus_only'] = True
        job_path = root/'job.json'
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding='utf-8')
        if config.live:
            self.bridge.directory = tempfile.TemporaryDirectory(prefix='holography_display_')
        self.focus_only = bool(focus_key)
        if focus_key:
            self.previous_task = self.config, self.geometry_result, self.alignment_result
            ui.hide()
            w.ccd_detail.focus.begin(config)
        else:
            w.ccd_detail.focus.hide()
            self.result_path = self.pending_alignment = None
            ui.begin_task()
            ui.alignmentSummary.setText('等待测量。')
        self.geometry_result = self.alignment_result = None
        self.config = config
        self.stopping = self.process_done = self.received_result = False
        self.worker_error = ''
        self.exit_code = None
        self.buffer = b''
        self.process = QtCore.QProcess(self)
        self.process.setWorkingDirectory(str(worker.parent))
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        environment.insert('PYTHONIOENCODING','utf-8')
        environment.insert('PYTHONUNBUFFERED','1')
        self.process.setProcessEnvironment(environment)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.readyReadStandardError.connect(self.read_error)
        self.process.finished.connect(self.finished_process)
        self.process.errorOccurred.connect(self.process_error)
        self.process.start(str(python), ['-u', str(worker), str(job_path)])
        ui.preferences.setValue('python',str(python))
        ui.preferences.setValue('worker', '' if worker.resolve() == ui.bundled_worker else str(worker))
        ui.preferences.setValue('output',ui.outputPath.text())
        ui.progress.setValue(0)
        ui.update_metrics()
        ui.update_controls()
        w.update_actions()
        self.log('开始；结果目录：'+str(root))
        if config.live:
            label = '预检起始曝光' if config.prepares_exposure else '本次固定曝光'
            self.log(f'{label} {config.exposure_for(self.original["ccdExposureSpinBox"]):g} μs，任务结束恢复原曝光。')

    def validate_exposure(self, exposure):
        limits=self.window.camera_parameters.get('exposure_range')
        if limits and not limits[0] <= exposure <= limits[1]:
            raise ValueError(f'曝光 {exposure:g} μs 超出当前相机范围 {limits[0]:g}～{limits[1]:g} μs。')

    def apply_preview_exposure(self):
        w=self.window
        if self.active or w.automation_active:
            raise ValueError('请等待当前硬件任务结束。')
        if not w.camera_ready or w.camera is None:
            raise ValueError('请先连接相机。')
        exposure=self.dialog.reconstruction_exposure_us.value()
        self.validate_exposure(exposure)
        w.camera.submit('parameters',exposure,w.camera_parameters['gain'],False)
        self.log(f'已请求重建预览曝光 {exposure:g} μs，并关闭自动曝光。')

    def hardware_signature(self, exposure=None, *, include_illumination=True):
        w = self.window
        values = read_values(w)
        names = [name for name in values if (name.startswith(('slm1','slm2','dmd','ccd','toupcam'))
                 and any(token in name for token in ('Rotation','Flip','Offset','Background','Exposure','Gain','Roi','Binning','Resolution','Format','Display','Monitor')))]
        identity = {'settings': {key:values[key] for key in names}, 'camera':w.camera_parameters,
                    'dmd_input':values.get('dmdInputPathEdit',''), 'dmd_sha256':None,
                    'displays':{key:device.display._asdict() for key,device in w.devices.items()
                                if hasattr(getattr(device,'display',None),'_asdict')}}
        if include_illumination and 'dmd' in w.devices:
            # DMD current image and test-pattern state affect illumination.
            qimage = w.images.get('dmd')
            if qimage is not None:
                bits = qimage.bits()
                bits.setsize(qimage.byteCount())
                identity['dmd_sha256'] = hashlib.sha256(bytes(bits)).hexdigest()
        # SDK ranges/ROIs may be tuples; files and worker RPC use JSON lists.
        # Compare one canonical representation before and after a round trip.
        identity=json.loads(json.dumps(identity, ensure_ascii=False))
        if exposure is not None:
            identity['settings']['ccdExposureSpinBox']=exposure
            identity['settings']['ccdAutoExposureCheckBox']=False
            identity['camera']['exposure']=exposure
            identity['camera']['auto']=False
        return identity

    def safe_path(self, value):
        path = Path(value).resolve()
        if self.root not in path.parents:
            raise ValueError('训练进程返回了结果目录之外的路径。')
        return path

    def read_output(self):
        if self.process is None:
            return
        self.buffer += bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line,self.buffer = self.buffer.split(b'\n',1)
            if not line.strip():
                continue
            try:
                message = json.loads(line.decode('utf-8'))
                self.handle(message)
            except Exception as exc:
                self.worker_error = '训练通信错误：'+str(exc)
                self.log(self.worker_error)
                self.cancel()
                break

    def read_error(self):
        if self.process is not None:
            message = bytes(self.process.readAllStandardError()).decode('utf-8',errors='replace').strip()
            if message:
                self.log(message)

    def handle(self, message):
        kind = message.get('type')
        if kind in ('log','error','progress','result'):
            self.log(message.get('message',''))
        if kind == 'error':
            self.worker_error = message.get('message','训练失败')
        elif kind == 'progress':
            self.dialog.progress.setValue(int(message['value']))
            if message.get('message') and not self.focus_only:
                self.dialog.message('运行中',message['message'])
        elif kind == 'metrics':
            self.dialog.update_metrics(message)
        elif kind == 'focus_sample' and self.focus_only and not self.stopping:
            self.window.ccd_detail.focus.sample(message['distance_mm'], message['best_mm'])
        elif kind == 'focus_repeat' and self.focus_only and not self.stopping:
            self.window.ccd_detail.focus.repeat(message)
        elif kind == 'focus_hold' and not self.stopping:
            if not self.focus_only or not self.hardware_active or self.capture_task is not None:
                raise ValueError('当前任务无法进入聚焦监测。')
            self.window.ccd_detail.focus.hold(message['report'])
            self.start_capture(self.original, message)
        elif kind == 'geometry_exposure_locked':
            if self.stopping or self.process_done:
                return
            if not self.hardware_active or self.config.operation != 'geometry' or not self.config.geometry_auto_exposure:
                raise ValueError('当前任务不允许更新自动标定曝光。')
            exposure = float(message['exposure_us'])
            field = self.dialog.geometry_exposure_us
            if not np.isfinite(exposure) or not field.minimum() <= exposure <= field.maximum():
                raise ValueError('自动标定返回了无效的锁定曝光值。')
            self.validate_exposure(exposure)
            field.setValue(exposure)
            self.log(f'已将几何标定曝光更新为 {exposure:g} μs，可随全息参数保存。')
        elif kind == 'preview':
            if message['kind'] not in ('target','simulation','camera','camera_raw'):
                raise ValueError('未知预览类型。')
            self.dialog.preview(message['kind'],self.safe_path(message['path']))
        elif kind == 'result':
            path = self.safe_path(message['path'])
            if self.focus_only:
                if path.name != 'focus_scan.json':
                    raise ValueError('聚焦测试结果不匹配，请检查外部 worker 版本。')
                self.window.ccd_detail.focus.report = json.loads(path.read_text(encoding='utf-8'))
                self.received_result = True
                return
            self.received_result = True
            if path.name == 'result.json':
                self.result_path = path
                info=json.loads(path.read_text(encoding='utf-8'))
                model_path=info.get('model_path')
                if model_path and not self.stopping:
                    # Existing input models may live outside this run; new
                    # versions must stay inside the worker result directory.
                    model_path=Path(model_path).resolve()
                    if str(model_path)!=str(Path(self.config.model_path).resolve()):
                        model_path=self.safe_path(str(model_path))
                    model_info=json.loads(model_path.read_text(encoding='utf-8'))
                    if model_info.get('validated'):
                        self.dialog.model_path.setText(str(model_path))
            elif path.name in ('geometry.json','registration.json'):
                self.geometry_result = path
            elif path.name == 'alignment.json' and self.config.operation == 'alignment':
                self.alignment_result = path
            elif path.name == 'lut.json' and not self.stopping:
                self.dialog.lut_panel.load_path(path)
            elif path.name == 'model.json' and not self.stopping:
                info=json.loads(path.read_text(encoding='utf-8'))
                if info.get('validated'):
                    self.dialog.model_path.setText(str(path))
                    self.log('已填入通过验证的模型路径；可切换到相机回环。')
        elif kind == 'capture':
            if self.stopping:
                return
            if not self.hardware_active or self.capture_task is not None:
                raise ValueError('当前任务不允许采集或上一事务尚未完成。')
            if self.point_selection is not None and self.point_selection.pending is not None:
                raise ValueError('请先完成当前定位图的框选。')
            paths = message['paths']
            aligning = self.config.operation == 'alignment'
            expected = set(self.config.active_slms) | ({'dmd'} if aligning else set())
            if set(paths) != expected:
                raise ValueError('训练请求与所选 SLM 不一致。')
            paths = {key:str(self.safe_path(path)) for key,path in paths.items()}
            native_layer = message.get('native_scan_layer')
            if native_layer is not None and (not aligning or native_layer not in ('slm1','slm2') or 'panel_delta' in message):
                raise ValueError('无效的面板照明扫描请求。')
            for key,path in paths.items():
                with Image.open(path) as image:
                    size = (self.config.align_dmd_width,self.config.align_dmd_height) if key=='dmd' else self.config.shape(key)[::-1]
                    if (self.config.operation == 'geometry' and self.config.geometry_method == 'dot_array'
                            or aligning and key in message.get('panel_delta', {})):
                        size = self.config.array_shape(key)[::-1]
                    if key == native_layer:
                        display = self.window.devices[key].display
                        size = (display.width, display.height)
                    if image.mode != 'L' or image.size != size:
                        raise ValueError('训练相位的尺寸或格式无效。')
            # A connected inactive SLM remains physically in the optical path;
            # set its entire panel to grey zero, then restore it at completion.
            for key in ('slm1','slm2'):
                if key in self.window.devices and key not in paths:
                    display = self.window.devices[key].display
                    path = self.root/(key+'_fixed_black.png')
                    if not path.exists():
                        Image.new('L',(display.width,display.height),0).save(path)
                    paths[key] = str(path)
            settings = dict(self.original)
            if native_layer is not None:
                # The scan raster already locates the tile in native panel pixels.
                for suffix in ('RotationSpinBox','HorizontalFlipCheckBox','VerticalFlipCheckBox','OffsetXSpinBox','OffsetYSpinBox'):
                    settings[native_layer+suffix] = 0
            if 'panel_delta' in message:
                delta = message['panel_delta']
                if not aligning or not isinstance(delta,dict) or len(delta)!=1:
                    raise ValueError('当前任务不允许试移面板。')
                key, shift = next(iter(delta.items()))
                if (key not in ('slm1','slm2') or not isinstance(shift,list) or len(shift)!=2
                        or any(type(v) is not int or abs(v)>self.config.align_limit for v in shift)):
                    raise ValueError('SLM 试移超过允许范围。')
                for axis,change in zip('XY',shift):
                    field = key+'Offset'+axis+'SpinBox'
                    value = settings[field]+change
                    widget = getattr(self.window,field)
                    if not widget.minimum()<=value<=widget.maximum():
                        raise ValueError('建议偏移超出面板控件范围。')
                    settings[field] = value
            settings['ccdExposureSpinBox']=self.config.exposure_for(settings['ccdExposureSpinBox'])
            if 'exposure_us' in message:
                if self.config.operation != 'geometry' and not self.config.prepares_exposure:
                    raise ValueError('当前任务不允许调整曝光。')
                exposure = float(message['exposure_us'])
                if not np.isfinite(exposure) or exposure <= 0:
                    raise ValueError('重拍曝光无效。')
                self.validate_exposure(exposure)
                settings['ccdExposureSpinBox'] = exposure
            settings['ccdAutoExposureCheckBox']=False
            for key in paths:
                if key != 'dmd' and key not in self.config.active_slms:
                    settings.update({key+'RotationSpinBox':0, key+'HorizontalFlipCheckBox':False,
                                     key+'VerticalFlipCheckBox':False,key+'OffsetXSpinBox':0,key+'OffsetYSpinBox':0})
            payload = {'paths':paths,'capture_path':str(self.safe_path(message['capture_path']))}
            if 'probe_roi' in message:
                payload['probe_roi'] = message['probe_roi']
            self.start_capture(settings, payload)
        elif kind == 'geometry_select':
            if self.stopping:
                return
            if self.point_selection is None:
                from .geometry_point_selection import GeometryPointSelection
                self.point_selection = GeometryPointSelection(self)
            self.point_selection.begin(message)

    def start_capture(self, settings, payload):
        task = HolographyCaptureTask(self.config,self.root,settings,payload,self)
        self.capture_task = self.bridge.task = task
        task.requested.connect(self.bridge.dispatch)
        task.finished.connect(self.finished_capture)
        task.start()

    def finished_capture(self):
        task = self.capture_task
        if task is None:
            return
        response = {'error':task.error} if task.error else task.result
        self.capture_task = self.bridge.task = None
        task.deleteLater()
        if not self.stopping and self.process is not None and not self.process_done:
            self.process.write((json.dumps(response,ensure_ascii=False)+'\n').encode('utf-8'))
        if self.process_done:
            self.cleanup()

    def process_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.worker_error = '无法启动外部 Python：'+self.process.errorString()
            self.process_done = True
            self.cleanup()

    def finished_process(self, code, status):
        self.read_output()
        self.read_error()
        self.exit_code = code
        self.process_done = True
        if self.capture_task is not None:
            self.capture_task.requestInterruption()
        else:
            self.cleanup()

    def cancel(self):
        if not self.active:
            return
        self.stopping = True
        if isinstance(self.capture_task, DmdImagingTask) and self.capture_task.isFinished():
            self.finish_imaging()
            return
        if self.point_selection is not None:
            self.point_selection.finish()
        if self.capture_task is not None:
            self.capture_task.requestInterruption()
        if self.hardware_active and self.window.camera is not None:
            self.window.camera.submit('cancel_calibration')
        if self.process is not None and not self.process_done:
            self.process.terminate()
            process = self.process
            QtCore.QTimer.singleShot(2000, lambda: self.kill_if_current(process))

    def kill_if_current(self, process):
        if self.process is process and process.state()!=QtCore.QProcess.NotRunning:
            process.kill()

    def restore_hardware(self, original):
        error = ''
        try:
            self.bridge.restore(original)
        except Exception as exc:
            error = '恢复显示失败：'+str(exc)
        if self.window.camera is not None:
            self.window.camera.submit('parameters',original['ccdExposureSpinBox'],
                                      original['ccdGainSpinBox'],original['ccdAutoExposureCheckBox'])
        if self.bridge.directory is not None:
            try:
                self.bridge.directory.cleanup()
            except OSError as exc:
                self.log('临时显示文件仍被 SDK 占用：'+str(exc))
            self.bridge.directory = None
        return error

    def cleanup(self):
        if self.capture_task is not None:
            return
        if self.point_selection is not None:
            self.point_selection.finish()
        had_hardware = self.original is not None
        if had_hardware:
            self.worker_error += self.restore_hardware(self.original)
        success = self.exit_code==0 and self.received_result and not self.worker_error and not self.stopping
        process,self.process = self.process,None
        if process is not None:
            process.deleteLater()
        self.original = None
        if success and self.geometry_result is not None:
            try:
                profile = json.loads(self.geometry_result.read_text(encoding='utf-8'))
                if self.config.array_focus_scan and 'focus_distance_mm' in profile:
                    field = self.config.mode+'_distance_mm'
                    distance = profile['focus_distance_mm']
                    if not .899*getattr(self.config,field) <= distance <= 1.101*getattr(self.config,field):
                        raise ValueError('扫描距离超出本次范围。')
                    getattr(self.dialog,field).setValue(distance)
                    self.log(f'已填入验证通过的 {self.config.mode.upper()} 聚焦距离 {distance:g} mm。')
                self.dialog.settings.show_profile(profile,self.geometry_result)
            except Exception as exc:
                self.worker_error = '几何结果读取失败：'+str(exc)
                success = False
        if success and self.alignment_result is not None:
            try:
                result = json.loads(self.alignment_result.read_text(encoding='utf-8'))
                if result['kind']!='dmd_slm_alignment' or result['status']!='verified_pending_confirmation':
                    raise ValueError('对准结果无效。')
                if (result.get('array_count', 81) != self.config.array_count
                        or result.get('array_mode') != self.config.array_mode):
                    raise ValueError('精修点阵与任务设置不符，请检查外部 worker 版本。')
                staged = self.config.array_count == 0
                label = '25 点粗标 → 49 点精标 → 9×9 验证' if staged else f'精修与复拍 {self.config.array_count} 点'
                lines = ['DMD 9×9 基准 · SLM '+label]
                for key in ('slm1','slm2'):
                    row = result['layers'][key]
                    x,y = row['delta_panel_px']
                    px,py = row['proposed_panel_px']
                    ex,ey = row['error_ccd_px']
                    cx,cy = row['coarse_delta_px']
                    fx,fy = row['fine_delta_px']
                    lines.append(f'{key.upper()}　粗移 ({cx:+d}, {cy:+d}) + 精修 ({fx:+d}, {fy:+d}) = 总补偿 ({x:+d}, {y:+d}) 面板 px　→　X {px}、Y {py}。'
                                 f'粗移后中心偏差 ({ex:+.1f}, {ey:+.1f}) CCD px，复拍残差 {row["verified_error_ccd_px"]:.2f} CCD px，'
                                 f'预计照明响应为最佳位置的 {row["relative_illumination_score"]:.1%}。')
                    if 'focus_distance_mm' in row:
                        lines[-1] += f' 聚焦距离 {row["focus_distance_mm"]:g} mm。'
                    if row.get('locked_exposure_us') is not None:
                        lines[-1] += f' 点阵曝光 {row["locked_exposure_us"]:g} μs。'
                    if staged:
                        if row['geometry'].get('stages') != [25,49,81]:
                            raise ValueError('缺少分阶段标定记录，请检查外部 worker 版本。')
                        lines[-1] += f' 精标 {row["verified_matched"]}/49 点，81 点最大误差 {row["verification_max_px"]:.2f} px。'
                    elif self.config.array_count != 81:
                        lines[-1] += f' 复拍匹配 {row["verified_matched"]}/{self.config.array_count} 点。'
                self.dialog.alignmentSummary.setText('\n'.join(lines))
                self.pending_alignment = result
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.worker_error = '无法读取对准结果：'+str(exc)
                success = False
        focus_only = self.focus_only
        if focus_only:
            self.focus_only = False
            self.config, self.geometry_result, self.alignment_result = self.previous_task
            self.window.ccd_detail.focus.finish(success, self.stopping, self.worker_error)
        state = 'completed' if success else 'cancelled' if self.stopping else 'failed'
        if self.root is not None:
            try:
                (self.root/'status.json').write_text(json.dumps({'status':state,'error':self.worker_error},ensure_ascii=False,indent=2),encoding='utf-8')
            except OSError as exc:
                self.log('状态保存失败：'+str(exc))
        self.log(('完成。'+('已恢复原显示。' if had_hardware else '') if success else '任务已停止：'+(self.worker_error or state)))
        self.dialog.progress.setValue(100 if success else 0)
        self.dialog.update_controls()
        if not focus_only:
            self.dialog.task_finished(success,self.stopping)
        self.finish_devices()

    def finish_devices(self):
        self.window.update_actions()
        if self.disconnect_after or self.window.closing:
            self.disconnect_after = False
            self.window.disconnect_devices()
            if self.window.closing and self.window.camera is None:
                self.window.close()

    def apply_alignment(self):
        from PyQt5 import QtWidgets
        from ..holography.geometry import geometry_hardware
        w = self.window
        result = self.pending_alignment
        if not result:
            raise ValueError('请先完成一次完整对准。')
        if QtWidgets.QMessageBox.question(self.dialog,'应用两片 SLM 的像素补偿',
                self.dialog.alignmentSummary.text()+'\n\n将以上 X、Y 写入主界面并刷新两片 SLM，确认应用？',
                QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.No,QtWidgets.QMessageBox.No)!=QtWidgets.QMessageBox.Yes:
            return
        if (self.active or self.pending_alignment is not result or w.disconnecting or not w.camera_ready
                or not all(key in w.devices and w.transform_editable(key) for key in ('dmd','slm1','slm2'))):
            raise ValueError('请在本次连接、设备空闲时应用。')
        if geometry_hardware(result['hardware']) != geometry_hardware(self.hardware_signature()):
            raise ValueError('设备、原偏移或显示设置已改变，请重新测量。')
        current = self.dialog.values().resolve_target_size()
        for field in ('mode','wavelength_nm','gray_inverted','inter_slm_mm','slm1_distance_mm','slm2_distance_mm','target_width_um',
                      'target_height_um','slm1_width','slm1_height','slm2_width','slm2_height','slm1_pitch_um',
                      'slm2_pitch_um','slm1_lut_source','slm2_lut_source','lut_profiles','align_dmd_width','align_dmd_height','align_tolerance_px','align_limit','align_step','align_scan_count','array_count',
                      'array_mode','geometry_search_roi','geometry_auto_exposure','geometry_exposure_target','camera_white','array_focus_scan'):
            if getattr(current,field)!=getattr(self.config,field):
                raise ValueError('光路或参考图案参数已改变，请重新测量。')
        if (current.array_count != 81 or current.array_mode != 'direct') and any(
                getattr(current, f) != getattr(self.config, f)
                for f in ('steps', 'learning_rate', 'sampling_um', 'slm1_sampling_um', 'slm2_sampling_um',
                          'layered_sampling', 'grid_margin', 'grid_limit', 'geometry_mapping')):
            raise ValueError('点阵参数已改变，请重新测量。')
        changes = {}
        original = read_values(w)
        for key in ('slm1','slm2'):
            row = result['layers'][key]
            for i,axis in enumerate('XY'):
                field = key+'Offset'+axis+'SpinBox'
                value = row['proposed_panel_px'][i]
                control = getattr(w,field)
                if (original[field]!=row['previous_panel_px'][i] or type(value) is not int
                        or value-original[field]!=row['delta_panel_px'][i]
                        or abs(value-original[field])>self.config.align_limit
                        or not control.minimum()<=value<=control.maximum()):
                    raise ValueError('原偏移或建议值无效，请重新测量。')
                changes[field] = value
        profiles = {}
        if current.array_count == 0:
            from ..holography.geometry import validate_profile
            expected = self.hardware_signature()
            expected['settings'].update(changes)
            for key,row in result['layers'].items():
                layer = current.alignment_probe(key)
                if current.array_focus_scan:
                    if not .899*getattr(layer,key+'_distance_mm') <= row['focus_distance_mm'] <= 1.101*getattr(layer,key+'_distance_mm'):
                        raise ValueError('对准测距结果超出扫描范围。')
                    setattr(layer,key+'_distance_mm',row['focus_distance_mm'])
                profiles[key] = row['geometry']
                validate_profile(profiles[key],layer,hardware=expected)
        def fields(values):
            for field in changes:
                widget = getattr(w,field)
                with QtCore.QSignalBlocker(widget):
                    widget.setValue(values[field])
            if w.settings is not None:
                w.settings.update({field:values[field] for field in changes})
        fields(changes)
        try:
            for key in ('slm1','slm2'):
                w.inputs.restore_display(key,{**original,**changes})
            path = self.alignment_result
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(result,status='applied'),ensure_ascii=False,indent=2),encoding='utf-8')
            temp.replace(path)
        except Exception as exc:
            fields(original)
            errors = []
            for key in ('slm1','slm2'):
                try:
                    w.inputs.restore_display(key,original)
                except Exception as rollback:
                    errors.append(f'{key}：{rollback}')
            if errors:
                self.pending_alignment = None
                self.dialog.update_controls()
                raise RuntimeError('补偿应用失败，设备恢复未确认：'+'，'.join(errors)) from exc
            raise
        self.pending_alignment = None
        if profiles:
            self.dialog.settings.alignment_applied(profiles)
        self.dialog.alignmentSummary.setText(self.dialog.alignmentSummary.text()+'\n已应用到主界面。')
        self.dialog.update_controls()
        self.log('已应用双 SLM 像素补偿，可在主界面保存配置。')

    def validate_result(self):
        data = json.loads(self.result_path.read_text(encoding='utf-8'))
        if data.get('schema') != 1:
            raise ValueError('未知全息结果格式。')
        config = HolographyConfig.from_dict(data['config']).validate()
        if set(data['paths']) != set(config.active_slms):
            raise ValueError('结果缺少所选 SLM 的相位。')
        paths = {}
        for key in config.active_slms:
            # Portable result directory: resolve known relative outputs, not old absolute paths.
            path = self.result_path.parent/key/'phase.png'
            with Image.open(path) as image:
                shape = phase_shape(config) if config.operation == 'direct' else config.shape(key)
                if image.mode!='L' or image.size!=shape[::-1]:
                    raise ValueError('导出的相位尺寸或位深不匹配。')
            paths[key] = str(path)
        return paths

    def apply_result(self):
        if self.active:
            raise ValueError('请等待任务结束。')
        paths = self.validate_result()
        w = self.window
        # Import exactly the selected SLM(s); retain the user's playback pairing preference.
        paired = w.synchronizeSlmsCheckBox.isChecked()
        with QtCore.QSignalBlocker(w.synchronizeSlmsCheckBox):
            w.synchronizeSlmsCheckBox.setChecked(len(paths)==2)
        try:
            w.inputs.import_inputs(paths)
        finally:
            with QtCore.QSignalBlocker(w.synchronizeSlmsCheckBox):
                w.synchronizeSlmsCheckBox.setChecked(paired)
            w.update_actions()
        self.log('相位已导入；已连接的所选 SLM 已显示。')
        if self.dialog.values().stage_exposure_enabled and w.camera_ready:
            self.apply_preview_exposure()
