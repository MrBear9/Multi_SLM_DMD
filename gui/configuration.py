"""JSON configuration and image conversion shared by the Qt window."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from ..utils.paths import resolve_path
from ..utils.camera_settings import selected_camera

DYNAMIC_CAMERA_FIELDS = {'toupcamDeviceComboBox', 'toupcamResolutionComboBox'}

PANEL_FIELDS = ('OffsetXSpinBox', 'OffsetYSpinBox', 'BackgroundSpinBox', 'FadeSpinBox')
SCHEMA_VERSION = 2
EDITORS = (QtWidgets.QLineEdit, QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox,
           QtWidgets.QComboBox, QtWidgets.QCheckBox)


def editors(window):
    # MainWindow registers its Designer controls before creating child dialogs
    # or transient panels. Their fields must never enter hardware configuration.
    registered = getattr(window, '_configuration_editors', None)
    if registered is not None:
        return registered
    return {w.objectName(): w for cls in EDITORS for w in window.findChildren(cls)
            if w.window() is window.window()
            and w.objectName() and not w.objectName().startswith('qt_')
            and not w.objectName().startswith('ccdDetail')
            and not w.objectName().endswith('FrameSpinBox')}


def centered_panel(values,key,*,native=False):
    settings = dict(values)
    for axis in 'XY':
        settings[key+'Offset'+axis+'SpinBox'] = 0
    if native:
        for suffix in ('RotationSpinBox','HorizontalFlipCheckBox','VerticalFlipCheckBox','BackgroundSpinBox','FadeSpinBox'):
            settings[key+suffix] = 0
    return settings


def read_values(window):
    result = {}
    for name, w in editors(window).items():
        if isinstance(w, QtWidgets.QLineEdit):
            result[name] = w.text()
        elif isinstance(w, QtWidgets.QCheckBox):
            result[name] = w.isChecked()
        elif isinstance(w, QtWidgets.QComboBox):
            result[name] = (w.currentData() or '') if name in DYNAMIC_CAMERA_FIELDS else w.currentText()
        else:
            result[name] = w.value()
    return result


def apply_values(window, values):
    """Validate the entire document before changing any widget."""
    if not isinstance(values, dict):
        raise ValueError('配置 values 必须是 JSON 对象。')
    controls = editors(window)
    values = dict(values)
    # Older configurations stored independent DMD and SLM settle times.
    if 'dmdSettleSpinBox' in values:
        dmd_delay = values.pop('dmdSettleSpinBox')
        if values.get('synchronizeDmdCcdCheckBox') or 'slmCaptureSettleSpinBox' not in values:
            values['slmCaptureSettleSpinBox'] = dmd_delay
    for prefix in ('ccd', 'toupcam'):
        old_key = prefix + 'PreviewIntervalSpinBox'
        if old_key in values:
            interval_ms = values.pop(old_key)
            if type(interval_ms) is not int or not 1 <= interval_ms <= 1000:
                raise ValueError(f'配置字段 {old_key} 的毫秒值无效：{interval_ms!r}')
            values.setdefault(prefix + 'PreviewRateSpinBox', 1000 / interval_ms)
    values.pop('ccdDetailAutoOpenCheckBox', None)  # Retired automatic page switching.
    if values.get('ccdZoomComboBox') == '1:1 像素':
        values['ccdZoomComboBox'] = '跟随第三页视野'
    for name, default in {'dmdOffsetXSpinBox': 0, 'dmdOffsetYSpinBox': 0, 'f4321EnabledCheckBox': False, 'toupcamEnabledCheckBox': False, 'dmdPixelModeComboBox': '保持原图',
                          'dmdThresholdSpinBox': 128, 'dmdDitherCheckBox': False,
                          'dmdInputRangeComboBox': '按位深范围', 'dmdBlackLevelSpinBox': 0.0,
                          'dmdWhiteLevelSpinBox': 65535.0,
                          'slmCaptureSourceComboBox': 'SLM 同步采集：关闭',
                          'slmCaptureSettleSpinBox': 0.5,
                          'ccdPreviewRateSpinBox': 60, 'toupcamPreviewRateSpinBox': 60}.items():
        if name in controls:
            values.setdefault(name, default)
    if values.get('dmdEnabledCheckBox', False) and values.get('f4321EnabledCheckBox', False):
        raise ValueError('第二页只有一路 DMD 预览，请只启用一种 DMD 硬件。')
    merged = {**read_values(window), **values}
    selected_camera(merged)
    if merged.get('synchronizeDmdCcdCheckBox', False) and merged.get('slmCaptureSourceComboBox') != 'SLM 同步采集：关闭':
        raise ValueError('DMD 和 SLM 同步采集只能选择一个来源。')
    # Older configuration files predate the orientation controls.
    transform_suffixes = ('RotationSpinBox', 'HorizontalFlipCheckBox', 'VerticalFlipCheckBox')
    for name in controls:
        if name.endswith(('BackgroundSpinBox', 'FadeSpinBox')):
            values.setdefault(name, 0)
        if name.endswith(transform_suffixes):
            values.setdefault(name, 0.0 if name.endswith('RotationSpinBox') else False)
    for name, value in values.items():
        if name not in controls:
            raise ValueError(f'未知配置字段：{name}')
        w = controls[name]
        if isinstance(w, QtWidgets.QLineEdit):
            valid = isinstance(value, str)
        elif isinstance(w, QtWidgets.QCheckBox):
            valid = isinstance(value, bool)
        elif isinstance(w, QtWidgets.QComboBox):
            valid = isinstance(value, str) and (name in DYNAMIC_CAMERA_FIELDS or w.findText(value) >= 0)
        else:
            valid = type(value) in (int, float) and w.minimum() <= value <= w.maximum()
            if isinstance(w, QtWidgets.QSpinBox):
                valid = valid and type(value) is int
        if not valid:
            raise ValueError(f'配置字段 {name} 的值无效：{value!r}')
    # Apply a complete orientation together; changing one field must not send
    # an intermediate pattern while the rest of the document is being loaded.
    blockers = [QtCore.QSignalBlocker(w) for name, w in controls.items()
                if name.endswith((*transform_suffixes, *PANEL_FIELDS)) or name.startswith('f4321')
                or name.startswith('toupcam') or name == 'ccdEnabledCheckBox'
                or name in ('slmCaptureSourceComboBox', 'synchronizeDmdCcdCheckBox')
                or name in ('dmdEnabledCheckBox', 'dmdPixelModeComboBox', 'dmdThresholdSpinBox',
                            'dmdDitherCheckBox', 'dmdInputRangeComboBox',
                            'dmdBlackLevelSpinBox', 'dmdWhiteLevelSpinBox')]
    try:
        for name, value in values.items():
            w = controls[name]
            if isinstance(w, QtWidgets.QLineEdit):
                w.setText(value)
            elif isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(value)
            elif isinstance(w, QtWidgets.QComboBox):
                if name in DYNAMIC_CAMERA_FIELDS:
                    index = w.findData(value)
                    if index < 0:
                        w.addItem(value or '自动选择', value)
                        index = w.count()-1
                    w.setCurrentIndex(index)
                else:
                    w.setCurrentText(value)
            else:
                w.setValue(value)
    finally:
        for blocker in blockers:
            blocker.unblock()


def write_configuration(path: Path, values: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps({'version': SCHEMA_VERSION, 'values': values},
                                        ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_configuration(path: Path):
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or document.get('version') not in (1, SCHEMA_VERSION):
        raise ValueError('不支持的配置版本。')
    values = document.get('values')
    if document['version'] == 1 and isinstance(values, dict):
        # Version 1 numbered the same devices in reverse optical order.
        prefixes = {'slm1': 'slm2', 'slm2': 'slm1'}
        values = {prefixes.get(key[:4], key[:4]) + key[4:]: value for key, value in values.items()}
        source = values.get('slmCaptureSourceComboBox')
        if source in ('SLM1 同步采集', 'SLM2 同步采集'):
            values['slmCaptureSourceComboBox'] = prefixes[source[:4].lower()].upper() + source[4:]
    return values


def input_path(value: str) -> Path:
    if not value.strip():
        raise ValueError('请填写输入路径。')
    return resolve_path(Path(value.strip()).expanduser())


def pil_qimage(path: Path) -> QtGui.QImage:
    with Image.open(path) as image:
        return pil_image_qimage(image)


def pil_image_qimage(image: Image.Image) -> QtGui.QImage:
    """Copy pixels from an already transformed image into Qt-owned storage."""
    if image.mode.startswith('I;16'):
        data = np.array(image, dtype=np.uint16, order='C')
        return QtGui.QImage(data.data, data.shape[1], data.shape[0], data.strides[0],
                            QtGui.QImage.Format_Grayscale16).copy()
    with image.convert('RGBA') as rgba:
        data = rgba.tobytes()
        return QtGui.QImage(data, rgba.width, rgba.height, rgba.width * 4,
                            QtGui.QImage.Format_RGBA8888).copy()


def camera_qimage(image: np.ndarray, *, metadata=None) -> QtGui.QImage:
    # Preview-only conversion. Capture files retain the original frame values.
    if (metadata or {}).get('preview_range'):
        low,high = metadata['preview_range']
        image = np.uint8(np.clip((image.astype(np.float32)-low)*(255/(high-low)),0,255))
    elif image.dtype != np.uint8:
        from ..holography.acquisition import white_level
        from ..holography.diagnostics import display_gray
        image = display_gray(image, white_level(255, metadata or {}, image))
    if image.ndim == 2:
        data = np.ascontiguousarray(image)
        fmt = QtGui.QImage.Format_Grayscale8
    else:
        data = np.ascontiguousarray(image[:, :, :3][:, :, ::-1])
        fmt = QtGui.QImage.Format_RGB888
    return QtGui.QImage(data.data, data.shape[1], data.shape[0], data.strides[0], fmt).copy()


def set_preview(label, image, fit=True):
    pixmap = QtGui.QPixmap.fromImage(image)
    if fit:
        pixmap = pixmap.scaled(label.contentsRect().size(), QtCore.Qt.KeepAspectRatio,
                              QtCore.Qt.FastTransformation)
    else:
        # Crop explicitly so a native-sized QPixmap cannot enlarge the layout.
        width, height = min(pixmap.width(), label.width()), min(pixmap.height(), label.height())
        pixmap = pixmap.copy((pixmap.width() - width) // 2, (pixmap.height() - height) // 2,
                             width, height)
    label.setPixmap(pixmap)
