"""Nonmodal progress and explicit loading of an offline SLM test pattern."""
import json
from PyQt5 import QtCore, QtGui, QtWidgets


class ArrayOptimizationDialog(QtWidgets.QDialog):
    ready = QtCore.pyqtSignal()
    load_requested = QtCore.pyqtSignal()

    def __init__(self, parent, key, root):
        super().__init__(parent)
        self.root = root
        self.buffer = b''
        self.error = ''
        self.stderr_tail = ''
        self.setWindowTitle(key.upper() + ' · 9×9 点阵全息优化')
        layout = QtWidgets.QVBoxLayout(self)
        self.message = QtWidgets.QLabel('正在启动外部 Python…')
        self.message.setWordWrap(True)
        self.preview = QtWidgets.QLabel()
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.hide()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        buttons = QtWidgets.QDialogButtonBox()
        self.load_button = buttons.addButton('加载到 ' + key.upper(), buttons.AcceptRole)
        self.load_button.setEnabled(False)
        self.close_button = buttons.addButton('取消计算', buttons.RejectRole)
        self.load_button.clicked.connect(self.load_requested)
        self.close_button.clicked.connect(self.reject)
        for widget in (self.message, self.preview, self.progress, buttons):
            layout.addWidget(widget)
        self.resize(390, self.sizeHint().height())
        self.process = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONIOENCODING', 'utf-8')
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.readyReadStandardError.connect(self.read_error)
        self.process.finished.connect(self.finished_process)
        self.process.errorOccurred.connect(self.process_error)

    def start(self, python, worker):
        self.show()
        self.process.setWorkingDirectory(str(worker.parent))
        self.process.start(str(python), ['-u', str(worker), str(self.root/'job.json')])

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(event, dict):
                continue
            if event.get('type') == 'progress':
                self.progress.setValue(event['value'])
                self.message.setText(event['message'])
            elif event.get('type') == 'error':
                self.error = event['message']

    def read_error(self):
        self.stderr_tail = (self.stderr_tail +
                            bytes(self.process.readAllStandardError()).decode('utf-8','replace'))[-2000:]

    def process_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.message.setText('外部 Python 启动失败：' + self.process.errorString())
            self.close_button.setText('关闭')

    def finished_process(self, code, status):
        self.read_output()
        self.read_error()
        self.close_button.setText('关闭')
        if code or status != QtCore.QProcess.NormalExit:
            self.message.setText(self.error or self.stderr_tail or '未生成点阵，请核对外部 worker 版本。')
            return
        try:
            result = json.loads((self.root/'array-result.json').read_text(encoding='utf-8'))
            summary = (f"已完成。模拟误差 {result['initial_loss']:.4f} → {result['best_loss']:.4f}，"
                       f"保留第 {result['best_step']} 步（第 0 步为直接版）。")
            if not (self.root/'optimized.png').is_file():
                raise ValueError('缺少相位图')
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.message.setText(f'点阵结果无效，请核对外部 worker 版本。{exc}')
            return
        if 'initial_outer' in result:
            before = result['initial_outer']
            reduction = 1-result['best_outer']/max(before, 1e-12)
            summary += f'\n中心灰度固定 · 模拟外围能量降低 {reduction:.1%}（均匀照明）'
        if 'phase_shape' in result:
            pixmap = QtGui.QPixmap(str(self.root/'simulation.png'))
            if not pixmap.isNull():
                self.preview.setPixmap(pixmap.scaled(420, 360, QtCore.Qt.KeepAspectRatio,
                                                     QtCore.Qt.SmoothTransformation))
                self.preview.show()
                summary += (f"\n目标面模拟光强 · {result['distance_mm']:g} mm · 中心区域"
                            f"\n相对峰值 −45 至 0 dB · 采样 {result['sampling_um']:g} μm")
                if 'marker_ids' in result:
                    summary += '\n左上 L 形三点 · 右上水平双点 · 左下垂直双点 · 右下单点'
                self.adjustSize()
        self.ready.emit()
        self.progress.setValue(100)
        self.message.setText(summary)
        self.load_button.setEnabled(True)

    def done(self, result):
        if self.process.state() != QtCore.QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished()
        super().done(result)
