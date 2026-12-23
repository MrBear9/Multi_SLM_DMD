"""Disclosure headers for the device forms on the configuration page."""
from PyQt5 import QtCore, QtWidgets


class ConfigurationSection(QtWidgets.QFrame):
    def __init__(self, form, enabled_box=None):
        super().__init__(form.parentWidget())
        title = form.title()
        self.setProperty('deviceSection', True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(0)
        header = QtWidgets.QHBoxLayout()
        layout.addLayout(header)

        toggle = QtWidgets.QToolButton(self)
        toggle.setObjectName(form.objectName() + 'Toggle')
        toggle.setText(title)
        toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        toggle.setArrowType(QtCore.Qt.RightArrow)
        toggle.setCheckable(True)
        toggle.setFocusPolicy(QtCore.Qt.StrongFocus)
        toggle.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        header.addWidget(toggle)
        if enabled_box is not None:
            enabled_box.setAccessibleName('启用' + title)
            enabled_box.setText('启用')
            header.addWidget(enabled_box)

        form.setProperty('sectionBody', True)
        form.setTitle('')
        layout.addWidget(form)
        form.hide()
        self.toggle = toggle
        self.form = form
        toggle.toggled.connect(self.set_expanded)

    def set_expanded(self, expanded):
        self.toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.form.setVisible(expanded)


def setup_configuration_sections(window):
    grid = window.deviceConfigurationGrid
    sections = []
    for prefix in ('dmd', 'slm1', 'slm2', 'ccd', 'f4321', 'toupcam', 'dmdConversion'):
        if prefix == 'dmdConversion':
            form = window.dmdConversionGroupBox
            enabled_box = None
        else:
            form = getattr(window, prefix + 'ConfigurationGroupBox')
            enabled_box = getattr(window, prefix + 'EnabledCheckBox')
            getattr(window, prefix + 'EnabledCheckBoxLabel').hide()
        position = grid.getItemPosition(grid.indexOf(form))
        grid.removeWidget(form)
        section = ConfigurationSection(form, enabled_box)
        grid.addWidget(section, *position, QtCore.Qt.AlignTop)
        sections.append((position, section))
    window.configurationContentLayout.addStretch(1)
    return sorted(sections)
