"""Replace desktop display inputs without reconnecting; explicit test patterns."""
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw
from PyQt5 import QtCore, QtWidgets

from ..utils.panel_fill import PanelFill
from .configuration import centered_panel, input_path, read_values
from .array_preview import ArrayPreview, preview_white
from .image_sequence import FrameError, indexed_paths, verify_frame

HOLOGRAPHY_PATTERNS = {'聚焦 / 菲涅尔': 'focus', '圆形相位区': 'disk', '轴锥': 'axicon'}
MANUAL_FRESNEL = '菲涅尔（手动周期）'
CALIBRATION_CHECKERBOARD = '中心棋盘格（标定）'
ARRAY_LABELS = {81:'9×9 聚焦点阵', 25:'25 点非对称', 49:'49 点非对称'}
ARRAY_METHODS = {'direct':'直接计算', 'optimized':'全息优化', 'split':'分区优化', 'full':'全幅联合优化'}
ARRAYS = {f'{label}（{method}）': (n, mode)
          for n, label in ARRAY_LABELS.items() for mode, method in ARRAY_METHODS.items()}
ALIGNMENT_ARRAY, OPTIMIZED_ARRAY = tuple(ARRAYS)[:2]


class LiveInputs:
    def __init__(self, window):
        self.window = window
        self.directory = None
        self.tests = {}
        self.remembered_frames = {}
        self.remembered_tests = {}
        self.loaded_sources = {}
        self.source_sizes = {}
        self.initial_black = set()
        self.quality_time = 0.
        self.quality_hint = ''
        self.manual_periods = {}
        self.array_cache = {}
        self.preview = ArrayPreview()
        self.array_job = None
        for key in ('dmd', 'slm1', 'slm2'):
            getattr(window, key + 'ImportImagesButton').clicked.connect(partial(self.choose_inputs, key))
            getattr(window, key + 'TestPatternButton').clicked.connect(partial(self.choose_test, key))

    def field(self, key):
        return self.window.dmd_input_field() if key == 'dmd' else key + 'InputPathEdit'

    def network(self, key):
        return key == 'dmd' and self.window.f4321EnabledCheckBox.isChecked()

    def group(self, key):
        w = self.window
        if key in ('slm1', 'slm2') and w.synchronizeSlmsCheckBox.isChecked() and all(
                w.device_enabled(k) for k in ('slm1', 'slm2')):
            return ('slm1', 'slm2')
        return (key,)

    def check_idle(self):
        w = self.window
        if w.automation_active or w.disconnecting or w.device_task is not None:
            raise ValueError('请等待标定、连接或上传操作完成。')

    def pause_inputs(self, keys):
        w = self.window
        for key in keys:
            w.pause(key)
        # Changing any optical pattern invalidates an outstanding exposure.
        if w.camera is not None:
            w.camera.submit('cancel_captures')
        if w.sync_capture_running():
            w.pause(w.capture_source())

    def choose_inputs(self, key, *_):
        w = self.window
        if self.network(key):
            return
        self.pause_inputs(self.group(key))
        menu = QtWidgets.QMenu(w)
        single = menu.addAction('选择单张图像')
        folder = menu.addAction('选择图像目录')
        action = menu.exec_(getattr(w, key + 'ImportImagesButton').mapToGlobal(QtCore.QPoint(0, 0)))
        if action not in (single, folder):
            return
        selections = {}
        for target in self.group(key):
            current = getattr(w, self.field(target)).text()
            if action == folder:
                path = QtWidgets.QFileDialog.getExistingDirectory(w, target.upper() + '：选择图像目录', current)
            else:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(w, target.upper() + '：选择图像', current,
                    'Images (*.png *.bmp *.jpg *.jpeg *.tif *.tiff)')
            if not path:
                return
            selections[target] = path
        self.import_safely(selections)

    def prepare_index(self, key, index, values, paths=None):
        """Prepare a candidate without changing either device of a synced pair."""
        w = self.window
        if paths is None:
            paths = w.paths[key]
        path = paths[index]
        expected = self.source_sizes.get(key) if key != 'dmd' and paths is w.paths[key] else None
        try:
            size = verify_frame(key, path, expected)
            return w.prepare_frame(key, index, values, path=path), size
        except Exception as exc:
            raise FrameError(f'{key.upper()} 第 {index + 1} 张（{path.name}）读取失败：{exc}') from exc

    def install_sequence(self, key, paths, index, prepared):
        w = self.window
        frame, size = prepared
        w.paths[key], w.indices[key] = paths, index
        w.retry_indices.pop(key, None)
        self.source_sizes[key] = size
        if key != 'dmd' and key in w.devices:
            w.devices[key].source_size = size
        spin = getattr(w, key + 'FrameSpinBox')
        with QtCore.QSignalBlocker(spin):
            spin.setRange(1, len(paths))
            spin.setValue(index + 1)
        getattr(w, key + 'TotalFramesLabel').setText(f'/ {len(paths)}')
        self.tests.pop(key, None)
        w.publish_frame(key, frame)
        if w.holography.dialog:
            w.holography.dialog.sync_input_sizes(key)

    def import_safely(self, selections):
        try:
            self.import_inputs(selections)
            return True
        except Exception as exc:
            w = self.window
            for key in selections:
                field = self.field(key)
                getattr(w, field).setText((w.settings or self.loaded_sources).get(field, ''))
            w.statusBar().showMessage(str(exc))
            if not isinstance(exc, InterruptedError):
                QtWidgets.QMessageBox.warning(w, '图像导入失败', str(exc))
            w.update_actions()
            return False

    def remember_frame(self, key):
        w = self.window
        paths, index = w.paths[key], w.indices[key]
        field = self.field(key)
        source = getattr(w, field).text().strip()
        self.remembered_tests.pop(field, None)
        if key in self.tests and key not in self.initial_black:
            self.remembered_tests[field] = (input_path(source) if source else None, self.tests[key])
        if source and 0 <= index < len(paths):
            self.remembered_frames[field] = (input_path(source), paths[index].name, index)

    def reconnect_index(self, key, paths, source):
        saved = self.remembered_frames.get(self.field(key))
        if not saved or not paths or input_path(source) != saved[0]:
            return None
        for index, path in enumerate(paths):
            if path.name == saved[1]:
                return index
        return min(saved[2], len(paths) - 1)

    def import_inputs(self, selections, *, reconnect=False):
        self.check_idle()
        w = self.window
        if any(self.network(key) for key in selections):
            raise ValueError('F4321 请使用现有图像上传流程。')
        self.pause_inputs(selections)
        values = read_values(w)
        candidates = {key: indexed_paths(w, key, input_path(text)) for key, text in selections.items()}
        if any(key in candidates for key in ('slm1', 'slm2')) and len(self.group('slm1')) == 2:
            pair = {key: candidates.get(key, w.paths[key]) for key in ('slm1', 'slm2')}
            if not pair['slm1'] or not w.pairs_match(pair):
                raise ValueError('双 SLM 新序列的名称和数量不匹配；请用“导入图像…”一起选择两路匹配输入。')
            # If only one path changed, also display frame 1 of its paired device.
            candidates.update(pair)
        index = 0
        if reconnect:
            indices = [self.reconnect_index(key, paths, selections[key]) for key, paths in candidates.items()]
            if indices[0] is not None and all(i == indices[0] for i in indices):
                index = indices[0]
        prepared = {key: self.prepare_index(key, index, values, paths)
                    for key, paths in candidates.items()}
        attempted = []
        try:
            for key, paths in candidates.items():
                if key in w.devices:
                    attempted.append(key)
                    w.devices[key].show(paths[index], values, calibration=True)
        except Exception as failure:
            restore_errors = []
            for key in attempted:
                try:
                    self.restore_display(key, values)
                except Exception as exc:
                    getattr(w, key + 'StateLabel').setText('● 画面恢复失败，请重新连接')
                    restore_errors.append(f'{key.upper()} 恢复失败：{exc}')
            if restore_errors:
                raise RuntimeError(f'导入显示失败：{failure}；' + '；'.join(restore_errors)) from failure
            raise
        for key, paths in candidates.items():
            self.install_sequence(key, paths, index, prepared[key])
        for key, text in selections.items():
            getattr(w, self.field(key)).setText(text)
            self.loaded_sources[self.field(key)] = text
            if w.settings is not None:
                w.settings[self.field(key)] = text
        w.update_actions()
        w.statusBar().showMessage(f'已显示第 {index + 1} 张图像；未触发采集。')

    def initialize(self):
        w = self.window
        keys = [key for key in w.devices if not self.network(key)]
        for key in keys:
            w.paths[key] = []
            w.indices[key] = 0
            getattr(w, key + 'TotalFramesLabel').setText('/ —')
            self.show_test(key, '全黑', initialize=True)
        handled = set()
        for key in keys:
            group = tuple(k for k in self.group(key) if k in keys)
            if key in handled:
                continue
            handled.update(group)
            selections = {k: getattr(w, self.field(k)).text() for k in group}
            if not any(text.strip() for text in selections.values()):
                continue
            try:
                self.import_inputs(selections, reconnect=True)
            except Exception as exc:
                for target in group:
                    label = getattr(w, target + 'FrameInfoLabel')
                    label.setText('输入未加载 · 保持全黑（悬停查看原因）')
                    label.setToolTip(str(exc))
        for key in keys:
            field = self.field(key)
            if not w.paths[key] and w.holography.dialog:
                w.holography.dialog.sync_input_sizes(key)
            saved = self.remembered_tests.get(field)
            if not saved:
                continue
            source = getattr(w, field).text().strip()
            if saved[0] != (input_path(source) if source else None) or not saved[1][1].is_file():
                continue
            if source and not w.paths[key]:
                continue
            self.display_test_file(key, *saved[1], read_values(w))
            self.tests[key] = saved[1]
            self.initial_black.discard(key)

    def exposure_hint(self, raw, exposure, metadata=None):
        """Report full-resolution clipping independently of the worker's preview meter."""
        if raw is None:
            return ''
        now = time.monotonic()
        if now-self.quality_time >= .8:
            from ..holography.diagnostics import gray_channel
            from ..holography.spot_detection import search_rect
            dialog = self.window.holography.dialog
            array = dialog is not None and any(name.startswith(tuple(ARRAYS)) for name,_ in self.tests.values())
            image = gray_channel(raw)
            try:
                x,y,w,h = search_rect(dialog.settings.search_roi if array else None,image.shape)
            except ValueError:
                return '请重选搜索 ROI'
            image = image[y:y+h,x:x+w]
            white = preview_white(dialog, metadata or {}, raw)
            peak = float(image.max())
            count = np.count_nonzero(image >= .99*white)
            self.quality_time = now
            self.quality_hint = f'峰值 {peak:g}/{white:g} ({peak/white:.1%})'
            if peak > white*1.01:
                self.quality_hint += '\n请核对白电平'
            elif count:
                limits = self.window.camera_parameters.get('exposure_range')
                minimum = limits and exposure <= limits[0]*1.01
                if array and minimum and count < .001*image.size and self.preview.dots and not any(d[2] for d in self.preview.dots):
                    action = '最低曝光，仍可定位'
                else:
                    action = '最低曝光，请衰减' if minimum else (
                        '自动调节中' if (metadata or {}).get('auto') else '请降低曝光')
                self.quality_hint += f'\n近饱和 {count/image.size:.3%} {action}'
        return self.quality_hint

    def choose_test(self, key, *_):
        w = self.window
        menu = QtWidgets.QMenu(w)
        actions = {menu.addAction(name): name for name in ('全黑', '全白', '棋盘格')}
        configure = None
        manual = None
        focus = None
        imaging = None
        centered = {}
        if key in ('dmd', 'slm2'):
            menu.addSeparator()
            imaging = menu.addAction('DMD 辅助成像（SLM2 自动微调）')
        if key in ('slm1','slm2'):
            menu.addSeparator()
            menus = {count: menu.addMenu(label) for count, label in ARRAY_LABELS.items()}
            for label, (count, mode) in ARRAYS.items():
                actions[menus[count].addAction(ARRAY_METHODS[mode])] = label
            focus = menu.addAction('自动扫描聚焦距离（连续至达标）')
            for name in HOLOGRAPHY_PATTERNS:
                action=menu.addAction(name)
                action.setToolTip('读取全息标定当前参数，生成目标中心的探测相位；按有效尺寸及当前偏移显示。')
                actions[action]=name
            manual=menu.addAction(MANUAL_FRESNEL+'…')
            actions[menu.addAction(CALIBRATION_CHECKERBOARD)]=CALIBRATION_CHECKERBOARD
            configure=menu.addAction('全息参数设置…')
            menu.addSeparator()
        mechanical = menu.addMenu('超限机械粗调 · 居中测量')
        if key == 'dmd':
            centered[mechanical.addAction('居中 DMD 辅助成像')] = partial(w.holography.start_imaging,centered=True)
        else:
            for label,(count,mode) in ARRAYS.items():
                if count in (25,49) and mode=='direct':
                    centered[mechanical.addAction(label)] = partial(self.show_test,key,label,centered=True)
            centered[mechanical.addAction('居中自动追焦')] = partial(w.holography.start,focus_key=key,centered=True)
        restore = menu.addAction('恢复当前输入图像')
        restore.setEnabled(bool(w.paths[key]))
        action = menu.exec_(getattr(w, key + 'TestPatternButton').mapToGlobal(QtCore.QPoint(0, 0)))
        if action in centered:
            w.guard(centered[action])
        elif imaging is not None and action == imaging:
            w.guard(w.holography.start_imaging)
        elif focus is not None and action == focus:
            w.guard(partial(w.holography.start, focus_key=key))
        elif manual is not None and action == manual:
            w.guard(partial(self.choose_manual_fresnel,key))
        elif configure is not None and action == configure:
            w.guard(w.holography.open)
        elif action == restore:
            w.guard(partial(self.restore_input, key))
        elif action in actions:
            w.guard(partial(self.show_test, key, actions[action]))

    def choose_manual_fresnel(self,key):
        self.check_idle()
        w=self.window
        # Keep this input local to the test menu. Holography distances, pattern
        # selection and saved calibration configuration are never overwritten.
        value,accepted=QtWidgets.QInputDialog.getDouble(w,key.upper()+' · 手动菲涅尔',
            '周期参数 P / px：中心至首个 2π 相位环的半径。\n'
            'P 越大，环纹越疏；各圈间隔不相等。\n'
            '首次默认 85 px 为测试预设，不是当前距离的自动计算结果。\n'
            '读取全息有效宽高和灰度方向；仅用于测试，不修改标定距离。\n'
            '此定义不保证与 Magic 软件的“周期”数值相同。',
            self.manual_periods.get(key,85.),1.,10000.,2)
        if not accepted:
            return
        self.show_test(key,MANUAL_FRESNEL,manual_period=value)
        self.manual_periods[key]=value

    def show_test(self, key, name, initialize=False, restoring=False, manual_period=None,centered=False):
        if not restoring:
            self.check_idle()
        w = self.window
        if key not in w.devices or self.network(key):
            raise ValueError('请先连接普通显示器 DMD 或 SLM。')
        if self.directory is None:
            self.directory = tempfile.TemporaryDirectory(prefix='optical_test_')
        display = w.devices[key].display
        path = Path(self.directory.name) / f'{key}_{uuid4().hex}.bmp'
        description=name
        if name in ARRAYS:
            from ..holography.sparse import generate_array, prepare_probe
            config = w.holography.array_test_config(key, *ARRAYS[name])
            h, width = config.array_shape(key)
            if width > display.width or h > display.height:
                raise ValueError(f'{key.upper()} 点阵超出当前面板。')
            if config.array_mode == 'direct':
                image = Image.fromarray(generate_array(config))
            else:
                prepare_probe(config)
                result = self.optimized_array_path(key, config, name)
                if result is None:
                    return
                with Image.open(result) as ready:
                    if ready.mode != 'L' or ready.size != (width,h):
                        raise ValueError('优化点阵输出的尺寸或灰度格式不匹配。')
                    image = ready.copy()
            description = (f'{name} · 跨度 {config.target_width_um:.0f} × {config.target_height_um:.0f} μm'
                           f' · {width}×{h} px · {getattr(config,key+"_distance_mm"):g} mm')
        elif name in HOLOGRAPHY_PATTERNS or name in (MANUAL_FRESNEL,CALIBRATION_CHECKERBOARD):
            from ..holography.probe_phase import focus_phase, manual_fresnel_phase
            config = w.holography.phase_test_config(key, HOLOGRAPHY_PATTERNS.get(name,'focus'))
            h,width=config.shape(key)
            if width>display.width or h>display.height:
                raise ValueError(f'{key.upper()} 全息有效区域超出当前面板，请在全息参数中调整。')
            if name==CALIBRATION_CHECKERBOARD:
                from ..holography.checkerboard import board
                image=Image.fromarray(board(config)[0])
                description=f'{name} · 格宽 {config.checker_cell_px} px · 内角点 {config.checker_columns}×{config.checker_rows}'
            elif name==MANUAL_FRESNEL:
                if manual_period is None:
                    raise ValueError('请从测试菜单输入手动菲涅尔周期。')
                image=Image.fromarray(manual_fresnel_phase(config,manual_period))
                description=f'{name} · P={manual_period:g} px'
            else:
                image=Image.fromarray(focus_phase(config,(0.,0.)))
        elif name in ('全黑','全白','棋盘格'):
            image = Image.new('L', (display.width, display.height), 255 if name == '全白' else 0)
        else:
            raise ValueError('未知测试图案：'+name)
        if name == '棋盘格':
            draw = ImageDraw.Draw(image)
            for y in range(0, image.height, 64):
                for x in range(0, image.width, 64):
                    if (x // 64 + y // 64) % 2:
                        draw.rectangle((x, y, x + 63, y + 63), fill=255)
        image.save(path)
        image.close()
        self.pause_inputs(self.group(key))
        if centered:
            description = '机械粗调 · '+description
        values = self.test_values(key, read_values(w), description)
        prepared = w.prepare_frame(key, 0, values, path=path)
        w.devices[key].show(path, values, calibration=True)
        w.publish_frame(key, prepared)
        self.quality_time = 0.
        self.tests[key] = (description, path)
        if name in ARRAYS:
            self.preview.probes[key] = (path, config)
        if initialize:
            self.initial_black.add(key)
        else:
            self.initial_black.discard(key)
        self.test_caption(key, description, initialize)
        w.update_actions()

    def optimized_array_path(self, key, settings, name):
        from .array_optimization import ArrayOptimizationDialog
        w = self.window
        data = asdict(settings)
        digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        if digest in self.array_cache:
            return self.array_cache[digest]
        if self.array_job is not None:
            if self.array_job.process.state() != QtCore.QProcess.NotRunning:
                self.array_job.raise_()
                self.array_job.activateWindow()
                w.statusBar().showMessage('已有点阵正在优化。可等待完成，或取消后生成另一组。', 6000)
                return None
            self.array_job.close()
        ui = w.holography.ensure_dialog()
        python = Path(ui.pythonPath.text().strip()).resolve()
        worker = Path(ui.workerPath.text().strip()).resolve()
        if not python.is_file() or not worker.is_file():
            raise ValueError('请在全息窗口「文件与环境」选择外部 Python 和 worker.py。')
        root = Path(self.directory.name)/uuid4().hex
        root.mkdir()
        (root/'job.json').write_text(json.dumps({'config':data, 'output':str(root)}), encoding='utf-8')
        dialog = ArrayOptimizationDialog(w, key, root)
        dialog.setWindowTitle(key.upper()+' · '+name)
        self.array_job = dialog
        def load_ready():
            dialog.accept()
            current = w.holography.array_test_config(key, *ARRAYS[name])
            if asdict(current) != data:
                w.statusBar().showMessage('点阵参数已更改，请重新选择优化版以生成当前参数的相位。', 8000)
                return
            self.show_test(key, name)
        def closed():
            self.array_job = None
            dialog.deleteLater()
        dialog.ready.connect(lambda: self.array_cache.update({digest:root/'optimized.png'}))
        dialog.load_requested.connect(lambda: w.guard(load_ready))
        dialog.finished.connect(closed)
        dialog.start(python, worker)
        return None

    @staticmethod
    def test_values(key, values, name):
        values = dict(values)
        if name in ('全黑','全白','棋盘格'):
            values = centered_panel(values,key,native=True)
        elif name.startswith('机械粗调 · '):
            values = centered_panel(values,key)
        if key == 'dmd':
            # Keep test pixels unconverted, but honour the binary surround.
            fill = PanelFill.from_settings(values, key)
            values.update(dmdPixelModeComboBox='保持原图', dmdBackgroundSpinBox=fill.gray,
                          dmdFadeSpinBox=fill.width)
        return values

    def current_path(self, key):
        if key in self.tests:
            return self.tests[key][1]
        paths = self.window.paths[key]
        return paths[self.window.indices[key]] if paths else ''

    def test_caption(self, key, description, initialize=False):
        label = getattr(self.window, key + 'FrameInfoLabel')
        label.setText('未加载输入图像 · 全屏零灰度' if initialize else f'测试图案：{description} · 未触发采集')
        label.setToolTip(label.text())

    def display_test_file(self, key, name, path, values):
        w = self.window
        values = self.test_values(key, values, name)
        prepared = w.prepare_frame(key, 0, values, path=path)
        w.devices[key].show(path, values, calibration=True)
        w.publish_frame(key, prepared)
        self.test_caption(key, name, key in self.initial_black)

    def restore_display(self, key, values):
        w = self.window
        if key in self.tests:
            # Restore the exact displayed pattern, even if holography parameters
            # have since changed. Regeneration is an explicit menu action.
            self.display_test_file(key, *self.tests[key], values)
        elif not w.paths[key]:
            self.show_test(key,'全黑',restoring=True)
        else:
            path = w.paths[key][w.indices[key]]
            prepared, _ = self.prepare_index(key, w.indices[key], values)
            w.devices[key].show(path, values, calibration=True)
            w.publish_frame(key, prepared)

    def restore_input(self, key):
        self.check_idle()
        self.pause_inputs(self.group(key))
        self.window.show_frame(key, self.window.indices[key])
        self.window.update_actions()

    def update_actions(self):
        w = self.window
        available = not (w.disconnecting or w.device_task is not None or w.automation_active)
        for key in ('dmd', 'slm1', 'slm2'):
            ordinary = not self.network(key)
            getattr(w, key + 'ImportImagesButton').setEnabled(available and ordinary and w.device_enabled(key))
            getattr(w, key + 'TestPatternButton').setEnabled(available and ordinary and key in w.devices)

    def close(self):
        if self.array_job is not None:
            self.array_job.reject()
        self.preview.pool.shutdown(wait=False)
        self.array_cache.clear()
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None
