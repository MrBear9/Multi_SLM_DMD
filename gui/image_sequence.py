"""Index filenames up front and validate only frames requested for display."""

from PIL import Image
from PyQt5 import QtCore, QtWidgets

from ..devices.magicholo_slm import controller as magic
from ..devices.zkwx_slm import controller as zkwx
from .device_task import DeviceTask


class FrameError(ValueError):
    """A sequence image could not be prepared for display."""


def frame_origin(key, size, display, values):
    x = values.get(key + 'OffsetXSpinBox', 0)
    y = values.get(key + 'OffsetYSpinBox', 0)
    if key in ('slm1', 'slm2'):
        driver = magic if key == 'slm1' else zkwx
        return driver.canvas_origin(size, display, x, y)
    width, height = size
    if width > display.width or height > display.height:
        raise ValueError('DMD 输入超过面板尺寸，不能原尺寸显示。')
    return (display.width-width)//2+x, (display.height-height)//2+y


def verify_frame(key, path, expected_size):
    with Image.open(path) as image:
        if key == 'slm1' and image.mode != 'L':
            raise ValueError('SLM1 仅支持 8 bit 单通道相位图。')
        if key == 'slm2' and image.mode not in {'1', 'L', 'I', 'I;16'}:
            raise ValueError('SLM2 需要单通道相位图。')
        if expected_size and image.size != expected_size:
            raise ValueError('同一路序列的图像尺寸必须一致。')
        # Pillow checks PNG chunk CRCs here. Preview rendering decodes pixels.
        size = image.size
        image.verify()
        return size


def indexed_paths(window, key, source):
    task = DeviceTask(lambda cancelled: zkwx.collect_images(source, None, None, cancelled=cancelled))
    task.start()
    if not task.wait(50):
        dialog = QtWidgets.QProgressDialog('正在索引图像目录…', '取消', 0, 0, window)
        dialog.setWindowTitle(key.upper() + ' · 导入图像')
        task.finished.connect(dialog.accept)
        try:
            # Moving focus off the path editor can emit editingFinished again.
            with QtCore.QSignalBlocker(getattr(window, window.inputs.field(key))):
                if not task.isFinished() and dialog.exec_() != QtWidgets.QDialog.Accepted:
                    task.requestInterruption()
                    raise InterruptedError('已取消图像导入。')
        finally:
            task.wait()
            dialog.deleteLater()
    if task.error is not None:
        raise ValueError(task.error)
    return task.result
