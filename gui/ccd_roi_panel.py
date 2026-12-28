"""Per-hardware calibrated ROI entries inside the CCD ROI annotation section."""
from PyQt5 import QtCore, QtWidgets

HARDWARE_ROIS = ('slm1', 'slm2', 'dmd')
ROI_TITLES = {'slm1': 'SLM1', 'slm2': 'SLM2', 'dmd': 'DMD'}
ROI_TEXT_COLORS = {'slm1': '#c0392b', 'slm2': '#0b7fa3', 'dmd': '#8a6400'}


class HardwareRoiRow(QtWidgets.QFrame):
    """One hardware entry: select it, then toggle its overlays independently."""

    selected = QtCore.pyqtSignal(str)
    removeRequested = QtCore.pyqtSignal(str)

    def __init__(self, key, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName('ccdHardwareRoiRow')
        self.setProperty('selected', False)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(3, 2, 3, 2)
        layout.setSpacing(4)
        name = ROI_TITLES[key]
        self.radio = QtWidgets.QRadioButton(name)
        self.radio.setObjectName(f'ccdDetailRoiSelect_{key}')
        self.radio.setStyleSheet(
            f'QRadioButton {{ color: {ROI_TEXT_COLORS[key]}; font-weight: 600; }}')
        self.radio.toggled.connect(self._radio_toggled)
        self.target = QtWidgets.QCheckBox('方向和目标 ROI')
        self.target.setObjectName(f'ccdDetailRoiTarget_{key}')
        self.target.setChecked(True)
        self.fov = QtWidgets.QCheckBox('外围视野')
        self.fov.setObjectName(f'ccdDetailRoiFov_{key}')
        self.fov.setChecked(True)
        layout.addWidget(self.radio)
        layout.addWidget(self.target)
        layout.addWidget(self.fov)
        self.limit = QtWidgets.QLabel()
        self.limit.setStyleSheet('color:#b42318; font-weight:600')
        self.limit.hide()
        layout.addWidget(self.limit)
        layout.addStretch(1)
        self.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)
        self.remove_action = QtWidgets.QAction(f'删除 {name} 的 ROI', self)
        self.remove_action.triggered.connect(lambda: self.removeRequested.emit(key))
        self.addAction(self.remove_action)
        self.set_tooltip()

    def _radio_toggled(self, checked):
        if checked:
            self.selected.emit(self.key)

    def set_selected(self, selected):
        selected = bool(selected)
        if bool(self.property('selected')) == selected:
            return
        self.setProperty('selected', selected)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def set_available(self, available, has_fov):
        self.radio.setEnabled(available)
        self.target.setEnabled(available)
        # A hidden FOV option keeps its previous checked state for later frames.
        self.fov.setEnabled(available and has_fov)

    def set_tooltip(self, unavailable=None):
        name = ROI_TITLES[self.key]
        if unavailable:
            for widget in (self.radio, self.target, self.fov):
                widget.setToolTip(unavailable)
            return
        self.radio.setToolTip(f'选择 {name}，查看状态并定位该硬件的标定 ROI')
        self.target.setToolTip(f'显示 {name} 的方向和目标 ROI（含评分 ROI）')
        self.fov.setToolTip(f'显示 {name} 的外围视野')


class HardwareRoiList(QtWidgets.QWidget):
    """Always show the three hardware entries; unavailable ones stay disabled."""

    selectionChanged = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('ccdDetailHardwareRoiList')
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)
        self.rows = {}
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        for key in HARDWARE_ROIS:
            row = HardwareRoiRow(key, self)
            self.rows[key] = row
            self.group.addButton(row.radio)
            row.selected.connect(self.selectionChanged)
            row.radio.toggled.connect(self._sync_style)
            layout.addWidget(row)
        self.setStyleSheet(
            'QWidget#ccdDetailHardwareRoiList { background: #f3f7fc; '
            'border: 1px solid #dbe5f1; border-radius: 6px; }'
            'QFrame#ccdHardwareRoiRow { background: transparent; border: 1px solid transparent; '
            'border-radius: 5px; }'
            'QFrame#ccdHardwareRoiRow[selected="true"] { background: #e4efff; '
            'border: 1px solid #9dbdf0; }')

    def _sync_style(self, *_):
        for row in self.rows.values():
            row.set_selected(row.radio.isChecked())

    def select(self, key):
        """Select an available hardware row as if the user clicked its name."""
        if key in self.rows and self.rows[key].radio.isEnabled():
            self.rows[key].radio.setChecked(True)

    def set_selected(self, key):
        """Reflect programmatic selection without rebuilding overlay events."""
        if key not in self.rows:
            self.group.setExclusive(False)
            for row in self.rows.values():
                with QtCore.QSignalBlocker(row.radio):
                    row.radio.setChecked(False)
                row.set_selected(False)
            self.group.setExclusive(True)
            return
        for name, row in self.rows.items():
            with QtCore.QSignalBlocker(row.radio):
                row.radio.setChecked(name == key)
            row.set_selected(name == key)
