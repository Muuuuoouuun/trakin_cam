"""TrackinCam 진입점."""
import sys

from PySide6 import QtWidgets

from trackincam.app.main_window import MainWindow
from trackincam.settings import AppSettings


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("TrackinCam")
    win = MainWindow(AppSettings.load())
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
