"""External-process orchestration; hardware remains owned by the main GUI."""
from contextlib import contextmanager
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
from .dmd_imaging import DmdImagingTask, ReferenceExposureTask
from .holography_hardware import HardwareBridge, CaptureTask
from .configuration import centered_panel, input_path, read_values
from ..holography.direct_plan import phase_shape


class HolographyCaptureTask(CaptureTask):
    def monitor_focus(self):
        from ..holography.focus_scan import focus_changed
        from ..holography.geometry_exposure import verify_locked_exposure
        report = self.payload['report']
        xy = np.asarray(self.payload['centers'], dtype=float)
        background = np.load(self.root/'captures'/'focus_background'/'raw.npy', allow_pickle=False)
        # No SDK parameter changes, SLM uploads or disk writes while holding.
        watch = replace(self.config, settle_seconds=.12, discard_frames=0, average_frames=1)
        changed = 0
        while not self.isInterruptionRequested() and changed < 5:
            raw, metadata, _ = self.io('capture', watch)
            frame = metadata[0]
            if frame.get('auto'):
                raise ValueError('聚焦监测期间相机没有保持固定曝光。')
            verify_locked_exposure(report['exposure_us'], frame.get('exposure', report['exposure_us']))
            moved = focus_changed(raw, background, xy, self.payload['white'], report['reference_score'])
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
        self.task_log = None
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
        self.centered_test = None
        self.dmd_focus_hint = None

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
            self.dialog.sync_input_sizes()
        return self.dialog

    def phase_test_config(self, key, probe):
        if key not in ('slm1','slm2'):
            raise ValueError('全息探测相位仅用于 SLM。')
        # Read current edits, including unsaved parameters, without changing the
        # selected mode/operation or requiring a target image and training Python.
        return replace(self.ensure_dialog().values(), mode=key, geometry_probe=probe)

    def array_test_config(self, key, count, method):
        settings = self.ensure_dialog().values()
        # Use the full-path propagation distance and the selected panel’s probe span.
        if settings.operation == 'alignment':
            probe = replace(settings, mode='dual').resolve_target_size().alignment_probe(key)
        else:
            probe = replace(settings, mode=key).resolve_target_size().dot_probe()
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
        if self.task_log is not None and message:
            try:
                with self.task_log.open('a', encoding='utf-8') as stream:
                    stream.write(f'[{datetime.now():%H:%M:%S}] {message}\n')
            except OSError as exc:
                self.task_log = None
                self.dialog.log.appendPlainText('任务日志写入失败：'+str(exc))

    def hardware_settings(self):
        w = self.window
        w.stop_device_activity()
        settings = read_values(w)
        # Preserve SDK precision instead of rewriting rounded UI values.
        settings.update(ccdExposureSpinBox=w.camera_parameters['exposure'],
                        ccdGainSpinBox=w.camera_parameters['gain'],
                        ccdAutoExposureCheckBox=w.camera_parameters.get('auto', False))
        return settings

    def start_imaging(self, *, centered=False):
        from ..holography.acquisition import sync_levels
        from ..holography.dmd_imaging import focal_length, imaging_probe
        w = self.window
        w.inputs.check_idle()
        if self.active:
            raise ValueError('请先完成当前全息任务。')
        if w.network_dmd() is not None or 'dmd' not in w.devices:
            raise ValueError('请连接普通显示器 DMD。')
        if 'slm2' not in w.devices:
            raise ValueError('辅助成像需要普通显示器 DMD 和 SLM2。')
        if w.demo or not w.camera_ready or w.camera is None or not w.camera.isRunning():
            raise ValueError('请连接真实 CCD 并等待采集就绪。')
        ui = self.ensure_dialog()
        # Borrow only camera and panel settings. No worker job or calibration result.
        c = replace(ui.values(), mode='slm2', operation='geometry', geometry_method='probes',
                    geometry_search_roi={}, average_frames=1)
        packet = w.camera_preview_packet
        sync_levels(c, w.camera_parameters, packet[0] if packet else None)
        display = w.devices['slm2'].display
        c = imaging_probe(c,dict(width=display.width,height=display.height))
        c.array_count = 49 if c.array_count == 49 else 25
        nominal = focal_length(c)
        dmd = w.devices['dmd'].display
        if not (64 <= c.align_dmd_width <= dmd.width and 64 <= c.align_dmd_height <= dmd.height):
            raise ValueError('DMD 参考区域尺寸无效或超出面板。')
        c.discard_frames = 0 if w.camera_parameters.get('camera', {}).get('vendor') == 'ToupTek' else min(1, c.discard_frames)
        c.settle_seconds = min(.1, c.settle_seconds)
        if not (c.geometry_auto_exposure and w.camera_parameters.get('exposure_range')):
            self.validate_exposure(w.camera_parameters['exposure'])
        self.original = self.hardware_settings()
        self.centered_test = 'dmd' if centered else None
        settings = centered_panel(self.original,'slm2',native=True)
        settings = centered_panel(settings,'slm1',native=True)
        if centered:
            settings = centered_panel(settings,'dmd')
        self.bridge.directory = tempfile.TemporaryDirectory(prefix='dmd_imaging_')
        task = DmdImagingTask(c, Path(self.bridge.directory.name), settings, dict(w.camera_parameters,dmd_focus_hint_mm=self.dmd_focus_hint), self)
        self.capture_task = self.bridge.task = task
        self.focus_only, self.stopping = True, False
        ui.hide()
        panel = w.ccd_detail.focus
        panel.begin_imaging(c, nominal)
        task.preview_pair.connect(w.ccd_detail.dmd_preview_pair)
        task.requested.connect(self.bridge.dispatch)
        task.progress.connect(panel.display)
        task.finished.connect(self.finish_imaging)
        w.update_actions()
        task.start()

    def prepare_batch(self, master, resume):
        from ..holography.config import HolographyConfig
        w = self.window
        if self.active:
            raise ValueError('请先结束当前测量。')
        settings = read_values(w)
        params = w.camera_parameters
        settings.update(ccdExposureSpinBox=params['exposure'],ccdGainSpinBox=params['gain'],ccdAutoExposureCheckBox=True)
        settle = w.slmCaptureSettleSpinBox.value() or .1
        config = HolographyConfig(average_frames=1,discard_frames=1,settle_seconds=max(.05,settle))
        payload = dict(params,region=w.ccd_detail.geometry_overlay.exposure_region())
        if 'dmd' in w.group_for(master) and w.network_dmd() is None and params.get('exposure_range'):
            payload['reference_size'] = w.inputs.source_sizes.get('dmd')
        self.bridge.directory = tempfile.TemporaryDirectory(prefix='ccd_batch_reference_')
        task = ReferenceExposureTask(config,Path(self.bridge.directory.name),settings,payload,self)
        self.capture_task = self.bridge.task = task
        self.focus_only,self.stopping = True,False
        task.requested.connect(self.bridge.dispatch)
        def finished():
            cancelled = self.stopping or w.disconnecting or w.closing
            self.capture_task = self.bridge.task = None
            self.focus_only = False
            error = task.error
            try:
                if payload.get('reference_size'):
                    w.inputs.restore_display('dmd',settings)
            except Exception as exc:
                error = f'恢复 DMD 输入失败：{exc}'
            try:
                self.bridge.directory.cleanup()
            except OSError as exc:
                self.log(f'参考图仍被设备占用：{exc}')
            self.bridge.directory = None
            if cancelled or error:
                if w.camera is not None:
                    w.camera.submit('parameters',settings['ccdExposureSpinBox'],settings['ccdGainSpinBox'],True)
                w.pause(master)
                if error and not cancelled:
                    w.on_camera_warning(error)
            else:
                w.batch_exposure = (master,settings,task.result)
                w.guard(resume)
            task.deleteLater()
            self.finish_devices()
        task.finished.connect(finished)
        w.update_actions()
        w.statusBar().showMessage('同步采集准备 · 黑白参考测光' if payload.get('reference_size') else '同步采集准备 · 锁定当前曝光')
        task.start()

    def update_imaging(self, task, *, diagnostic=False):
        if self.stopping or self.capture_task is not task:
            return
        panel = self.window.ccd_detail.focus
        overlay = self.window.ccd_detail.geometry_overlay
        f,warning = task.result
        detail = self.window.ccd_detail
        # The last unshifted capture confirms this particular lens and exposure.
        detail.dmd_locked = not warning and detail.dmd_pair is not None and detail.dmd_pair[0][0] is task.packet[0]
        if warning:
            overlay.mark_unconfirmed('dmd')
            if diagnostic:
                self.window.capture_export.hold_imaging(task)
            else:
                self.window.capture_export.held = None
                self.window.capture_export.update_actions()
            panel.display(f'{f:.3f} mm · ROI 待复测 · {warning}', '#ffcd75')
            return
        self.dmd_focus_hint = f
        c = task.config
        overlay.remember_dmd(*task.reference,self.hardware_signature(include_illumination=False),
            '辅助成像 ROI',task.centers,True,[c.align_dmd_width,c.align_dmd_height],
            [c.reference_width,c.reference_height],matrix=task.mapping,centered=bool(self.centered_test))
        self.window.capture_export.hold_imaging(task)
        panel.display(f'保持焦距 {f:.3f} mm · 正在监测点阵', '#63f7a5')

    def finish_imaging(self):
        task = self.capture_task
        if not isinstance(task, DmdImagingTask) or self.sender() is not task:
            return
        panel = self.window.ccd_detail.focus
        self.window.ccd_detail.end_dmd_preview()
        self.window.capture_export.held = None
        self.capture_task = self.bridge.task = None
        self.focus_only = False
        error = self.restore_hardware(self.original)
        self.original = None
        if not self.stopping or error:
            panel.display(error or task.error, '#ffb190', 26)
            panel.exit.setEnabled(True)
        else:
            panel.hide()
        task.deleteLater()
        self.finish_devices()

    def start(self, operation=None, *, array_count=None, focus_key=None,centered=False):
        if self.active:
            raise ValueError('请先完成当前全息任务。')
        w, ui = self.window, self.ensure_dialog()
        if w.camera_ready:
            packet = w.camera_preview_packet
            ui.sync_camera_levels(w.camera_parameters, packet[0] if packet else None)
        config = ui.values().resolve_target_size()
        focus_target_um = None
        if focus_key:
            # The probe may be narrowed by sampling bandwidth; keep the requested
            # target so the preliminary outline extrapolates to it.
            focus_target_um = [config.target_width_um, config.target_height_um]
            active = w.inputs.preview.probes.get(focus_key)
            if active and w.inputs.tests.get(focus_key,(None,None))[1] == active[0]:
                config.array_count = active[1].array_count
                centered = centered or w.inputs.tests[focus_key][0].startswith('机械粗调 · ')
            if centered and config.array_count not in (25,49):
                config.array_count = 25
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
        from ..holography.target import image_job
        config = image_job(config)
        if config.live:
            limits = w.camera_parameters.get('exposure_range')
            if config.operation in ('geometry','alignment') and config.geometry_auto_exposure and not limits:
                config.geometry_auto_exposure = False
                self.log('相机未提供曝光范围，使用固定曝光。')
        if config.operation == 'geometry':
            from ..holography.geometry_limits import validate_probe_bandwidth
            if config.geometry_method=='dot_array':
                from ..holography.sparse import prepare_probe
                layer = config if focus_key else config.dot_probe()
                for probe in layer.calibration_probes():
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
            self.validate_exposure(w.camera_parameters['exposure'])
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
                if config.operation == 'alignment':
                    h, width = config.alignment_probe(key).array_shape(key)
                elif config.operation == 'geometry' and config.geometry_method == 'dot_array':
                    h, width = layer.array_shape(key)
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
        root = input_path(ui.outputPath.text()) / (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6])
        root.mkdir(parents=True, exist_ok=False)
        self.root = root
        hardware = self.hardware_signature(self.original['ccdExposureSpinBox']) if config.live else None
        job = {'config': asdict(config), 'output': str(root), 'hardware': hardware}
        if config.operation=='alignment':
            job['dmd_focus_hint_mm'] = self.dmd_focus_hint
        if focus_key:
            job['focus_only'] = True
            if centered:
                job['centered_panel'] = focus_key
                hardware['settings'] = centered_panel(hardware['settings'],focus_key)
            if focus_target_um:
                job['focus_target_um'] = focus_target_um
        job_path = root/'job.json'
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding='utf-8')
        if config.live:
            self.bridge.directory = tempfile.TemporaryDirectory(prefix='holography_display_')
        self.focus_only = bool(focus_key)
        self.centered_test = focus_key if centered else None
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
        self.task_log = root/'task.log'
        self.process.start(str(python), ['-u', str(worker), str(job_path)])
        ui.preferences.setValue('python',str(python))
        ui.preferences.setValue('worker', '' if worker.resolve() == ui.bundled_worker else str(worker))
        ui.progress.setValue(0)
        ui.update_metrics()
        ui.update_controls()
        w.update_actions()
        self.log('开始；结果目录：'+str(root))
        if config.live:
            label = '预检起始曝光' if config.prepares_exposure else '本次固定曝光'
            self.log(f'{label} {self.original["ccdExposureSpinBox"]:g} μs，任务结束恢复原曝光。')

    def validate_exposure(self, exposure):
        limits=self.window.camera_parameters.get('exposure_range')
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError('相机曝光读数无效。')
        if limits and not limits[0] <= exposure <= limits[1]:
            raise ValueError(f'曝光 {exposure:g} μs 超出当前相机范围 {limits[0]:g}～{limits[1]:g} μs。')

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

    def move_bounds(self, key, original, orientation=None, *, probe=False):
        from ..holography.alignment_moves import panel_bounds
        display = self.window.devices[key].display
        hw = dict(settings=original,displays={key:dict(width=display.width,height=display.height)})
        return panel_bounds(self.config,hw,key,orientation,probe=probe)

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
            if message['report'].get('roi_warning'):
                overlay = self.window.ccd_detail.geometry_overlay
                overlay.mark_unconfirmed(self.config.mode)
            elif message['report'].get('roi_estimate'):
                self.window.ccd_detail.geometry_overlay.remember_focus(
                    message['report'], self.hardware_signature(include_illumination=False),centered=bool(self.centered_test))
            self.start_capture(self.original, message)
        elif kind == 'geometry_exposure_locked':
            if self.stopping or self.process_done:
                return
            if not self.hardware_active or self.config.operation != 'geometry' or not self.config.geometry_auto_exposure:
                raise ValueError('当前任务不允许更新自动标定曝光。')
            exposure = float(message['exposure_us'])
            self.validate_exposure(exposure)
            self.log(f'本次几何标定曝光已锁定为 {exposure:g} μs。')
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
        elif kind == 'alignment_coordinates' and self.config.operation == 'alignment':
            path = self.safe_path(message['path'])
            report = json.loads(path.read_text(encoding='utf-8'))
            self.window.ccd_detail.geometry_overlay.remember_coordinates(report)
        elif kind == 'capture':
            if self.stopping:
                return
            if not self.hardware_active or self.capture_task is not None:
                raise ValueError('当前任务不允许采集或上一事务尚未完成。')
            if self.point_selection is not None and self.point_selection.pending is not None:
                raise ValueError('请先完成当前定位图的框选。')
            paths = message['paths']
            aligning = self.config.operation == 'alignment'
            if aligning and message.get('alignment_protocol') != 3:
                raise ValueError('当前外部 worker 未支持三设备坐标对准。请在“文件与环境”选择本版的 holography/worker.py。')
            expected = set(self.config.active_slms) | ({'dmd'} if aligning else set())
            if set(paths) != expected:
                raise ValueError('训练请求与所选 SLM 不一致。')
            paths = {key:str(self.safe_path(path)) for key,path in paths.items()}
            relay = message.get('dmd_relay',False)
            if relay and (not aligning or 'panel_delta' in message):
                raise ValueError('无效的 DMD 辅助成像请求。')
            for key,path in paths.items():
                with Image.open(path) as image:
                    size = (self.config.align_dmd_width,self.config.align_dmd_height) if key=='dmd' else self.config.shape(key)[::-1]
                    if self.config.operation == 'geometry' and self.config.geometry_method == 'dot_array':
                        probe = self.config if self.focus_only else self.config.dot_probe()
                        size = probe.array_shape(key)[::-1]
                    elif aligning and key in message.get('panel_delta', {}):
                        size = self.config.alignment_probe(key).array_shape(key)[::-1]
                    if relay and key == 'slm2':
                        from ..holography.dmd_imaging import imaging_probe
                        display = self.window.devices[key].display
                        size = imaging_probe(replace(self.config,mode=key),dict(width=display.width,height=display.height)).shape(key)[::-1]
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
            if self.centered_test:
                settings = centered_panel(settings,self.centered_test)
            if relay:
                move = message.get('dmd_delta',[0,0])
                if not isinstance(move,list) or len(move)!=2 or any(type(v) is not int for v in move):
                    raise ValueError('DMD 加载区域试移量无效。')
                if any(move):
                    low,high = self.move_bounds('dmd',settings)
                    if np.any(move<low) or np.any(move>high):
                        raise ValueError('DMD 加载区域平移超出面板可用范围。')
                    for axis,v in zip('XY',move):
                        settings['dmdOffset'+axis+'SpinBox'] += v
                # Keep the auxiliary imaging lens in fixed panel coordinates, including the drift check.
                settings = centered_panel(settings,'slm2',native=True)
            if 'panel_delta' in message:
                delta = message['panel_delta']
                if not aligning or not isinstance(delta,dict) or len(delta)!=1:
                    raise ValueError('当前任务不允许试移面板。')
                key, shift = next(iter(delta.items()))
                if (key not in ('slm1','slm2') or not isinstance(shift,list) or len(shift)!=2
                        or any(type(v) is not int for v in shift)):
                    raise ValueError('SLM 试移超过允许范围。')
                for axis,change in zip('XY',shift):
                    field = key+'Offset'+axis+'SpinBox'
                    value = settings[field]+change
                    widget = getattr(self.window,field)
                    if not widget.minimum()<=value<=widget.maximum():
                        raise ValueError('建议偏移超出面板控件范围。')
                    settings[field] = value
                if 'panel_orientation' in message:
                    settings.update(self.checked_orientation(key,message['panel_orientation']))
                    low,high = self.move_bounds(key,self.original,settings,probe=True)
                    if np.any(shift<low) or np.any(shift>high):
                        raise ValueError(f'{key.upper()} 试移将裁掉标定点阵。')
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
        key,self.centered_test = self.centered_test,None
        previous = self.window.inputs.tests.pop(key,None) if key and self.window.paths[key] else None
        try:
            self.bridge.restore(original)
        except Exception as exc:
            if previous:
                self.window.inputs.tests[key] = previous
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
        if self.config and self.config.operation == 'alignment' and self.root and (self.root/'coordinates.json').is_file():
            try:
                coordinates = json.loads((self.root/'coordinates.json').read_text(encoding='utf-8'))
                if coordinates.get('reference_focus'):
                    self.dmd_focus_hint = coordinates['reference_focus']['selected_mm']
                self.window.ccd_detail.geometry_overlay.remember_coordinates(coordinates)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.log('补偿前坐标无法显示：'+str(exc))
        if success and self.alignment_result is not None:
            try:
                result = json.loads(self.alignment_result.read_text(encoding='utf-8'))
                if result['kind']!='dmd_slm_alignment' or result['status'] not in ('verified_pending_confirmation','partial_pending_confirmation'):
                    raise ValueError('对准结果无效。')
                if (result.get('array_count', 81) != self.config.array_count
                        or result.get('array_mode') != self.config.array_mode):
                    raise ValueError('精修点阵与任务设置不符，请检查外部 worker 版本。')
                focus = result['reference_focus']
                cx,cy = result['reference_ccd_px']
                lines = [f'DMD 基准原点 ({cx:.2f}, {cy:.2f}) CCD px · 49 点辅助成像　透镜焦距 {focus["selected_mm"]:.3f} mm，'
                         f'理论 {focus["theory_mm"]:.3f} mm，偏差 {focus["error_mm"]:+.3f} mm。']
                if any(result.get('dmd_delta_panel_px',[])):
                    dx,dy = result['dmd_delta_panel_px']
                    lines.append(f'DMD 加载区域建议平移 ({dx:+d}, {dy:+d}) 面板 px 至共同原点。')
                for key,row in result['layers'].items():
                    direction = self.checked_orientation(key,row['orientation'])
                    px,py = row['proposed_panel_px']
                    flips = '、'.join(label for field,label in [('Horizontal','水平'),('Vertical','垂直')]
                                    if direction[key+field+'FlipCheckBox']) or '无'
                    lines.append(f'{key.upper()}　实测聚焦 {row["focus_distance_mm"]:.3f} mm，理论 {row["theory_distance_mm"]:.3f} mm，'
                                 f'偏差 {row["focus_error_mm"]:+.3f} mm。'
                                 f'　建议面板位置 X {px}、Y {py} px，旋转 {direction[key+"RotationSpinBox"]:+.1f}°，翻转 {flips}。'
                                 f'　中心 / 方向残差 {row["verified_error_ccd_px"]:.2f} / {row["verified_axis_error_px"]:.2f} px，'
                                 f'精标 {row["verified_matched"]}/49 点，81 点验证最大误差 {row["verification_max_px"]:.2f} px。')
                    if any(row.get('limited_axes',[])):
                        for axis,limited,required,used in zip('XY',row['limited_axes'],row['required_delta_panel_px'],row['delta_panel_px']):
                            if limited:
                                lines.append(f'<b style="color:#b42318">{key.upper()} 面板 {axis} 超限：所需 {int(required):+d}，'
                                             f'限内补偿 {int(used):+d} px。</b>')
                        if row['aligned'] is False:
                            dx,dy = row['remaining_ccd_px']
                            lines.append(f'应用后粗调 {key.upper()}，使光斑中心在原始 CCD 上移动 '
                                         f'({-dx:+.2f}, {-dy:+.2f}) px 至 DMD 原点。')
                self.dialog.alignmentSummary.setText('<br>'.join(lines))
                self.pending_alignment = result
                if result['status']=='partial_pending_confirmation':
                    self.window.ccd_detail.geometry_overlay.show_pending_limits(result)
                if 'original_coordinates' not in result:
                    self.window.ccd_detail.geometry_overlay.remember_dmd(
                        result.get('reference_quad_ccd_px'),result['reference_ccd_px'],
                        result.get('raw_shape'),result['hardware'],centers=result.get('reference_centers_ccd_px'),
                        pattern_size=result.get('reference_pattern_size_px'),image_size=result.get('reference_size_px'),matrix=result.get('reference_matrix'))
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
        self.task_log = None
        self.dialog.progress.setValue(100 if success else 0)
        self.dialog.update_controls()
        if not focus_only:
            self.dialog.task_finished(success,self.stopping)
            if success and self.pending_alignment and self.pending_alignment.get('aligned') is False:
                self.dialog.message('部分对准','限内补偿已复拍，请查看标红轴及剩余 CCD 偏移。')
        self.finish_devices()

    def finish_devices(self):
        self.window.update_actions()
        if self.disconnect_after or self.window.closing:
            self.disconnect_after = False
            self.window.disconnect_devices()
            if self.window.closing and self.window.camera is None:
                self.window.close()

    @staticmethod
    def checked_orientation(key, values):
        rotation = key+'RotationSpinBox'
        flips = [key+side+'FlipCheckBox' for side in ('Horizontal','Vertical')]
        if (not isinstance(values,dict) or set(values)!={rotation,*flips}
                or type(values[rotation]) not in (int,float) or not -180 <= values[rotation] <= 180
                or any(type(values[k]) is not bool for k in flips)):
            raise ValueError('无效的面板方向补偿。')
        return values

    @contextmanager
    def applied_panel_settings(self, original, changes, devices):
        w = self.window
        def fields(values):
            for field in changes:
                widget = getattr(w,field)
                with QtCore.QSignalBlocker(widget):
                    if field.endswith("CheckBox"):
                        widget.setChecked(values[field])
                    else:
                        widget.setValue(values[field])
            if w.settings is not None:
                w.settings.update({field:values[field] for field in changes})
        fields(changes)
        try:
            for key in devices:
                w.inputs.restore_display(key,{**original,**changes})
            yield
        except Exception as exc:
            fields(original)
            errors = []
            for key in devices:
                try:
                    w.inputs.restore_display(key,original)
                except Exception as rollback:
                    errors.append(f'{key}：{rollback}')
            if errors:
                self.pending_alignment = None
                self.dialog.update_controls()
                raise RuntimeError('补偿应用失败，设备恢复未确认：'+'，'.join(errors)) from exc
            raise

    def apply_alignment(self):
        from PyQt5 import QtWidgets
        from ..holography.geometry import geometry_hardware
        w = self.window
        result = self.pending_alignment
        if not result:
            raise ValueError('请先完成一次完整对准。')
        if QtWidgets.QMessageBox.question(self.dialog,'应用光路对准补偿',
                self.dialog.alignmentSummary.text()+'<br><br>将以上复拍过的加载区域位置和面板方向写入主界面，确认应用？',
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
                      'slm2_pitch_um','slm1_lut_source','slm2_lut_source','lut_profiles','reference_width','reference_height','align_dmd_width','align_dmd_height','align_tolerance_px','align_edge_margin','align_step','dmd_focus_range_percent','dmd_focus_coarse_step_mm','dmd_focus_fine_step_mm','focus_range_percent','focus_coarse_step_mm','focus_fine_step_mm','array_count',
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
        dmd_move = result.get('dmd_delta_panel_px',[0,0])
        devices = ['slm1','slm2']
        if any(dmd_move):
            low,high = self.move_bounds('dmd',original)
            if len(dmd_move)!=2 or any(type(v) is not int for v in dmd_move) or np.any(dmd_move<low) or np.any(dmd_move>high):
                raise ValueError('DMD 加载区域偏移超出范围。')
            for axis,v in zip('XY',dmd_move):
                field = 'dmdOffset'+axis+'SpinBox'
                changes[field] = original[field]+v
            devices.insert(0,'dmd')
        for key in ('slm1','slm2'):
            row = result['layers'][key]
            changes.update(self.checked_orientation(key,row['orientation']))
            low,high = self.move_bounds(key,original,changes)
            for i,axis in enumerate('XY'):
                field = key+'Offset'+axis+'SpinBox'
                value = row['proposed_panel_px'][i]
                control = getattr(w,field)
                if (original[field]!=row['previous_panel_px'][i] or type(value) is not int
                        or value-original[field]!=row['delta_panel_px'][i]
                        or not low[i]<=value-original[field]<=high[i]
                        or not control.minimum()<=value<=control.maximum()):
                    raise ValueError('原偏移或建议值无效，请重新测量。')
                changes[field] = value
        profiles = {}
        if current.array_count == 0:
            from ..holography.geometry import validate_profile
            expected = self.hardware_signature()
            expected['settings'].update(changes)
            for key,row in result['layers'].items():
                layer = current.alignment_target(key)
                if current.array_focus_scan:
                    low,high = layer.focus_bounds()
                    if not low <= row['focus_distance_mm'] <= high:
                        raise ValueError('对准测距结果超出扫描范围。')
                    setattr(layer,key+'_distance_mm',row['focus_distance_mm'])
                profiles[key] = row['geometry']
                validate_profile(profiles[key],layer,hardware=expected)
        previous_hashes = {key:p['hardware'].get('dmd_sha256') for key,p in profiles.items()}
        try:
            with self.applied_panel_settings(original,changes,devices):
                if any(dmd_move):
                    signature = self.hardware_signature()
                    for profile in profiles.values():
                        profile['hardware']['dmd_sha256'] = signature['dmd_sha256']
                path = self.alignment_result
                temp = path.with_suffix('.tmp')
                status = 'partial_applied' if result.get('aligned') is False else 'applied'
                temp.write_text(json.dumps(dict(result,status=status),ensure_ascii=False,indent=2),encoding='utf-8')
                temp.replace(path)
        except Exception as exc:
            if any(dmd_move):
                for key,profile in profiles.items():
                    profile['hardware']['dmd_sha256'] = previous_hashes[key]
            raise
        self.pending_alignment = None
        w.ccd_detail.geometry_overlay.alignment_applied(result,current)
        if profiles:
            self.dialog.settings.alignment_applied(profiles)
        self.dialog.alignmentSummary.setText(self.dialog.alignmentSummary.text()+'<br>已应用到主界面。')
        self.dialog.update_controls()
        self.log('已应用复拍验证的位置与方向，可在主界面保存配置。')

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
