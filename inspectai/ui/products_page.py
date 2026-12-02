"""Manage product models and teach new products from good images."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ..engine import list_images
from ..storage import Settings, list_models, model_meta, models_dir
from .workers import TrainThread

QUALITY_LABELS = {
    "fast": "Fast - 1% memory bank (recommended, trains in minutes)",
    "balanced": "Balanced - 5% memory bank",
    "accurate": "Accurate - 10% memory bank (slower training, larger model)",
}


class TrainDialog(QDialog):
    trained = Signal(str)

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.thread: TrainThread | None = None
        self.images: list[Path] = []
        self.setWindowTitle("Train new product")
        self.setMinimumWidth(620)
        lay = QVBoxLayout(self)
        intro = QLabel("Show InspectAI what a <b>good</b> product looks like. Choose a folder with "
                       "<b>at least 10 (ideally 100-300) photos of good parts only</b>, taken with the same "
                       "camera, distance and lighting as on the line. No defect images are needed.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        self.name = QLineEdit(placeholderText="e.g. screw, bottle_cap, pcb_board_A")
        form.addRow("Product name", self.name)
        folder_row = QHBoxLayout()
        self.folder = QLineEdit(readOnly=True, placeholderText="Folder of GOOD images")
        folder_row.addWidget(self.folder)
        folder_row.addWidget(QPushButton("Browse…", clicked=self.browse))
        form.addRow("Good images", folder_row)
        self.count = QLabel("", objectName="Muted")
        form.addRow("", self.count)
        self.quality = QComboBox()
        for k, v in QUALITY_LABELS.items():
            self.quality.addItem(v, k)
        form.addRow("Quality", self.quality)
        lay.addLayout(form)
        self.progress = QProgressBar(maximum=1000)
        lay.addWidget(self.progress)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFixedHeight(130)
        lay.addWidget(self.log)
        btns = QHBoxLayout()
        btns.addStretch()
        self.close_btn = QPushButton("Close", clicked=self.reject)
        self.train_btn = QPushButton("Start training", objectName="Primary", clicked=self.start)
        btns.addWidget(self.close_btn)
        btns.addWidget(self.train_btn)
        lay.addLayout(btns)

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder with images of GOOD products")
        if not folder:
            return
        self.folder.setText(folder)
        self.images = list_images(folder)
        n = len(self.images)
        self.count.setText(f"{n} images found" + ("" if n >= 10 else " - at least 10 are required"))
        if not self.name.text():
            self.name.setText(_slug(Path(folder).parent.name if Path(folder).name in ("good", "ok") else Path(folder).name))

    def start(self):
        name = _slug(self.name.text())
        if not name:
            QMessageBox.warning(self, "Missing name", "Please enter a product name.")
            return
        if len(self.images) < 10:
            QMessageBox.warning(self, "Not enough images", "Choose a folder with at least 10 good images.")
            return
        out = models_dir() / f"{name}.pt"
        if out.exists() and QMessageBox.question(self, "Overwrite?", f"A product named '{name}' exists. Replace it?") != QMessageBox.Yes:
            return
        self.train_btn.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.log.appendPlainText(f"Training '{name}' on {len(self.images)} images…")
        self.thread = TrainThread(name, self.images, self.quality.currentData(), self.settings.device, out)
        self.thread.progress.connect(self._on_progress)
        self.thread.finished_ok.connect(self._on_done)
        self.thread.failed.connect(self._on_fail)
        self.thread.start()

    def _on_progress(self, f: float, msg: str):
        self.progress.setValue(int(f * 1000))
        last = self.log.document().lastBlock().text()
        if msg.split(" ")[0] != last.split(" ")[0]:
            self.log.appendPlainText(msg)
        else:  # replace repeating progress line
            cursor = self.log.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            cursor.select(cursor.SelectionType.BlockUnderCursor)
            cursor.removeSelectedText()
            self.log.appendPlainText(msg)

    def _on_done(self, path: str):
        meta = model_meta(Path(path))
        self.log.appendPlainText(f"✔ Saved. Memory bank: {meta.get('memory_bank_size')} patches. "
                                 f"Calibrated on {meta.get('n_val_images')} held-out good images.")
        self.close_btn.setEnabled(True)
        self.close_btn.setText("Done")
        self.trained.emit(path)

    def _on_fail(self, msg: str):
        self.log.appendPlainText("✖ Training failed:\n" + msg)
        self.train_btn.setEnabled(True)
        self.close_btn.setEnabled(True)

    def reject(self):
        if self.thread and self.thread.isRunning():
            return  # don't close mid-training
        super().reject()


class ProductsPage(QWidget):
    models_changed = Signal(str)  # path to select ("" = keep)

    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        head = QHBoxLayout()
        head.addWidget(QLabel("Products", objectName="PageTitle"))
        head.addStretch()
        head.addWidget(QPushButton("Open models folder", clicked=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(models_dir())))))
        head.addWidget(QPushButton("Delete selected", objectName="Danger", clicked=self.delete))
        head.addWidget(QPushButton("＋  Train new product", objectName="Primary", clicked=self.train))
        lay.addLayout(head)
        sub = QLabel("Each product has its own model, learned only from images of good parts.", objectName="Muted")
        lay.addWidget(sub)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Product", "Created", "Training images", "Calibration images",
                                              "Memory bank", "Training time", "File"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        lay.addWidget(self.table, 1)
        self.refresh()

    def refresh(self):
        models = list_models()
        self.table.setRowCount(len(models))
        for r, p in enumerate(models):
            m = model_meta(p)
            vals = [m.get("name", p.stem), m.get("created", ""), m.get("n_train_images", ""),
                    m.get("n_val_images", ""), f"{m.get('memory_bank_size', '')} patches",
                    f"{m.get('train_seconds', 0):.0f} s", p.name]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                it.setData(Qt.UserRole, str(p))
                self.table.setItem(r, c, it)

    def train(self):
        dlg = TrainDialog(self.settings, self)
        dlg.trained.connect(lambda path: (self.refresh(), self.models_changed.emit(path)))
        dlg.exec()

    def delete(self):
        row = self.table.currentRow()
        if row < 0:
            return
        path = Path(self.table.item(row, 0).data(Qt.UserRole))
        if QMessageBox.question(self, "Delete product", f"Delete the model '{path.stem}'? History is kept.") != QMessageBox.Yes:
            return
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
        self.refresh()
        self.models_changed.emit("")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", text.strip()).strip("_")[:60]
