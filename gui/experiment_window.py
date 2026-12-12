"""Independent task windows for the optical bench."""
from PyQt5 import QtCore, QtWidgets


class ExperimentWindow(QtWidgets.QDialog):
    def __init__(self, main_window):
        # On Windows an owned dialog stays above its owner even when non-modal.
        super().__init__(None, QtCore.Qt.Window)
        self.setStyleSheet(main_window.styleSheet())
        self.setWindowIcon(main_window.windowIcon())

    def present(self):
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~QtCore.Qt.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
