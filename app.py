"""InspectAI desktop application - run with:  python app.py"""

import sys

from PySide6.QtWidgets import QApplication

from inspectai.ui.main_window import MainWindow
from inspectai.ui.theme import QSS


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("InspectAI")
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
