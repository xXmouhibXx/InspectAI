"""Main window: sidebar navigation + pages."""

from __future__ import annotations

from PySide6.QtCore import QThread
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from .. import APP_NAME, __version__
from ..storage import History, Settings
from .history_page import HistoryPage
from .inspection_page import InspectionPage
from .products_page import ProductsPage
from .settings_page import SettingsPage
from .stats_page import StatsPage
from .workers import InferenceWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} - Visual Quality Inspection")
        self.resize(1440, 860)
        self.settings = Settings.load()
        self.history = History()

        # inference thread
        self.thread = QThread(self)
        self.worker = InferenceWorker()
        self.worker.moveToThread(self.thread)
        self.thread.start()

        root = QWidget(objectName="Root")
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        side = QWidget(objectName="Sidebar")
        side.setFixedWidth(210)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 12)
        sv.setSpacing(2)
        sv.addWidget(QLabel("◉ InspectAI", objectName="Logo"))
        sv.addWidget(QLabel("Visual quality inspection", objectName="LogoSub"))

        self.stack = QStackedWidget()
        self.inspection = InspectionPage(self.settings, self.history)
        self.products = ProductsPage(self.settings)
        self.hist_page = HistoryPage(self.history)
        self.stats = StatsPage(self.history)
        self.settings_page = SettingsPage(self.settings)
        pages = [("Inspection", self.inspection), ("Products", self.products), ("History", self.hist_page),
                 ("Statistics", self.stats), ("Settings", self.settings_page)]
        icons = ["▣", "◆", "☰", "▤", "⚙"]
        self.nav = QButtonGroup(self)
        for i, ((name, page), icon) in enumerate(zip(pages, icons)):
            self.stack.addWidget(page)
            b = QPushButton(f"{icon}   {name}", objectName="Nav", checkable=True)
            b.clicked.connect(lambda _=False, i=i: self.stack.setCurrentIndex(i))
            self.nav.addButton(b, i)
            sv.addWidget(b)
        self.nav.button(0).setChecked(True)
        sv.addStretch()
        sv.addWidget(QLabel(f"  v{__version__}", objectName="Muted"))
        h.addWidget(side)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        # wiring
        self.inspection.request_load.connect(self.worker.load_model)
        self.inspection.request_inspect.connect(self.worker.inspect)
        self.worker.model_loaded.connect(self.inspection.on_model_loaded)
        self.worker.result_ready.connect(self.inspection.on_result)
        self.worker.error.connect(self.inspection.on_error)
        self.inspection.status.connect(lambda m: self.statusBar().showMessage(m, 8000))
        self.products.models_changed.connect(self._models_changed)
        self.settings_page.changed.connect(lambda reload: self.inspection.reload_current() if reload else None)
        QShortcut(QKeySequence("Space"), self, activated=self._space)

        self.statusBar().showMessage("Ready")
        self.inspection.refresh_models()

    def _models_changed(self, path: str):
        self.inspection.refresh_models(select=path or None)

    def _space(self):
        if self.stack.currentWidget() is self.inspection:
            self.inspection.inspect_now()

    def closeEvent(self, e):
        self.inspection.shutdown()
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(e)
