"""Qt DMD output and adapters around the two existing SLM SDKs."""
from __future__ import annotations

from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from ..devices.zkwx_slm import sdk as zkwx
from ..devices.zkwx_slm import controller as zkwx_images
from ..devices.magicholo_slm import sdk as magic
from ..devices.magicholo_slm import controller as magic_images
from ..utils.image_transforms import ImageTransform
from ..utils.panel_fill import PanelFill
from ..utils.dmd_images import DmdImageOptions, prepare_image
from .configuration import input_path, pil_image_qimage


class DmdOutput(QtWidgets.QWidget):
    closed = QtCore.pyqtSignal()

    def __init__(self, geometry, show_cursor=False):
        super().__init__(None, QtCore.Qt.Window | QtCore.Qt.FramelessWindowHint)
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.setWindowTitle('DMD · 原始像素输出')
        self.setGeometry(*geometry)
        self.offset = (0, 0)
        self.image = None
        self.set_cursor(show_cursor)
        self.winId()
        screen = next((s for s in QtWidgets.QApplication.screens()
                       if s.geometry() == QtCore.QRect(*geometry)), None)
        if screen is None:
            raise ValueError('Qt 与 Windows 显示器坐标不一致，请检查显示缩放设置。')
        self.windowHandle().setScreen(screen)
        self.showFullScreen()

    def set_cursor(self, visible):
        self.setCursor(QtCore.Qt.ArrowCursor if visible else QtCore.Qt.BlankCursor)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtCore.Qt.black)
        if self.image is not None:
            painter.drawImage((self.width() - self.image.width()) // 2 + self.offset[0],
                              (self.height() - self.image.height()) // 2 + self.offset[1], self.image)

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.closed.emit()
        event.accept()


class DisplayAdapter:
    def __init__(self, key, settings, paths, demo=False, *, occupied=(), displays=()):
        self.key, self.demo = key, demo
        self.sdk = self.output = self.display = None
        self.geometry = None
        self.settings = settings
        self.source_size = None
        transform = ImageTransform.from_settings(settings, key)
        try:
            if demo:
                size = (1920, 1080)
                self.geometry = ((0, 1920, 3840)[('dmd', 'slm1', 'slm2').index(key)], 0, *size)
                self.display = magic.SDKDisplay(0, 'DEMO', *self.geometry, False) if key == 'slm1' else zkwx.Monitor(0, *self.geometry, False)
            elif key in ('dmd', 'slm2'):
                index = settings[key + 'MonitorSpinBox']
                self.display = zkwx_images.select_monitor(zkwx.enumerate_monitors(),
                    None if index == -1 else index, occupied=occupied, label=key.upper(), displays=displays)
                if key == 'slm2':
                    self.sdk = zkwx.ZhongkeTimeoutSDK(input_path(settings['slm2SdkPathEdit']))
            else:
                self.sdk = magic.HDSLM8BitSDK(input_path(settings['slm1SdkPathEdit']))
                self.named_displays = self.sdk.list_displays()
                self.display = magic_images.select_display(self.named_displays,
                    None if settings['slm1DisplaySpinBox'] == -1 else settings['slm1DisplaySpinBox'])
            self.geometry = (self.display.left, self.display.top, self.display.width, self.display.height)
            if not paths:
                return  # Connection and zero-grey initialization need no user images.
            if key == 'slm1':
                size = magic_images.validate_images(paths, self.display, transform)
                magic_images.canvas_origin(size, self.display, settings['slm1OffsetXSpinBox'], settings['slm1OffsetYSpinBox'])
            elif key == 'slm2':
                size = zkwx_images.validate_images(paths, self.display, transform)
                zkwx_images.canvas_origin(size, self.display,
                    settings.get('slm2OffsetXSpinBox', 0), settings.get('slm2OffsetYSpinBox', 0))
            else:
                for path in paths:
                    with Image.open(path) as image:
                        image.verify()
                        self._dmd_size(transform.output_size(image.size), path)
            if key in ('slm1', 'slm2'):
                with Image.open(paths[0]) as image:
                    self.source_size = image.size
        except Exception:
            self.close()
            raise

    def open(self):
        if self.demo:
            return
        if self.key == 'dmd':
            self.output = DmdOutput(self.geometry, self.settings['dmdShowCursorCheckBox'])
        elif self.key == 'slm2':
            self.sdk.open()
        else:
            self.sdk.open(self.display.index)

    def show(self, path, settings, *, calibration=False):
        transform = ImageTransform.from_settings(settings, self.key)
        fill = PanelFill.from_settings(settings, self.key)
        if self.key == 'slm1':
            with Image.open(path) as image:
                if not calibration:
                    self._slm_source_size(image.size, path)
                origin = magic_images.canvas_origin(transform.output_size(image.size), self.display,
                    settings['slm1OffsetXSpinBox'], settings['slm1OffsetYSpinBox'])
            data = magic_images.prepare_canvas(path, self.display, origin, fill.gray, transform, fill.width)
            if not self.demo:
                self.sdk.show_8bit(self.display.index, self.display.width, self.display.height, data)
        elif self.key == 'slm2':
            offset_x = settings.get('slm2OffsetXSpinBox', 0)
            offset_y = settings.get('slm2OffsetYSpinBox', 0)
            with Image.open(path) as image:
                image.verify()
                if image.mode not in {'1', 'L', 'I', 'I;16'}:
                    raise ValueError(f'SLM2 phase image must be single-channel grayscale: {path}')
                if not calibration:
                    self._slm_source_size(image.size, path)
                zkwx_images.canvas_origin(transform.output_size(image.size), self.display, offset_x, offset_y)
            if not self.demo:
                self.sdk.dll.Timeout_ShowWindow(True)
                if transform.is_identity and not fill.enabled:
                    self.sdk.show(path, self.display, 16, offset_x, offset_y)
                else:
                    self.sdk.show(path, self.display, 16, offset_x, offset_y, transform=transform, fill=fill)
        else:
            with prepare_image(path, DmdImageOptions.from_settings(settings)) as source:
                w, h = transform.output_size(source.size)
                self._dmd_size((w, h), path)
                offset = (settings.get('dmdOffsetXSpinBox', 0), settings.get('dmdOffsetYSpinBox', 0))
                if fill.enabled:
                    size = self.display.width, self.display.height
                    origin = (size[0]-w)//2 + offset[0], (size[1]-h)//2 + offset[1]
                    output = fill.canvas(source, transform, size, origin)
                    offset = (0, 0)
                else:
                    output = transform.apply_pil(source)
                with output as oriented:
                    if not self.demo:
                        image = pil_image_qimage(oriented)
                        if image.width() > self.output.width() or image.height() > self.output.height():
                            raise ValueError('DMD 旋转后的输入超过输出尺寸，禁止裁切。')
                        self.output.offset = offset
                        self.output.image = image
                        self.output.set_cursor(settings['dmdShowCursorCheckBox'])
                        self.output.repaint()

    def _dmd_size(self, size, path):
        if size[0] > self.display.width or size[1] > self.display.height:
            raise ValueError(f'DMD 图像 {path.name} 旋转后超出显示器尺寸，禁止拉伸或裁切。')

    def _slm_source_size(self, size, path):
        if self.source_size is not None and size != self.source_size:
            raise ValueError(f'SLM 相位图 {path.name} 尺寸已变化；同一序列必须保持原始尺寸一致。')

    def blank(self):
        if not self.demo and self.key == 'slm2' and self.sdk is not None:
            self.sdk.dll.Timeout_ShowWindow(False)

    def close(self):
        if self.output is not None:
            output, self.output = self.output, None
            output.blockSignals(True)
            output.close()
            output.deleteLater()
        if self.sdk is not None:
            sdk, self.sdk = self.sdk, None
            sdk.close()
