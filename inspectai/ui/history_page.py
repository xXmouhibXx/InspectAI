"""Searchable inspection history with CSV export and image viewer."""

from __future__ import annotations

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDateEdit, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from PIL import Image
import numpy as np

from ..storage import History
from . import theme
from .widgets import ImageView

COLUMNS = [("id", "#"), ("ts", "Time"), ("product", "Product"), ("result", "Result"), ("score", "Score"),
           ("inference_ms", "ms"), ("station", "Station"), ("operator", "Operator"), ("source", "Source"),
           ("image_path", "Image saved")]


class ImageDialog(QDialog):
    def __init__(self, row, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Inspection #{row['id']} - {row['result']} - {row['ts']}")
        self.resize(1000, 560)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"<b>{row['product']}</b> · {row['result']} · score {row['score']:.2f} · {row['source']}"))
        h = QHBoxLayout()
        for path in (row["image_path"], row["heatmap_path"]):
            v = ImageView("Image not saved")
            if path:
                try:
                    v.set_array(np.asarray(Image.open(path).convert("RGB")))
                except Exception:  # noqa: BLE001
                    pass
            h.addWidget(v)
        lay.addLayout(h, 1)


class HistoryPage(QWidget):
    def __init__(self, history: History):
        super().__init__()
        self.history = history
        self.rows = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        head = QHBoxLayout()
        head.addWidget(QLabel("History", objectName="PageTitle"))
        head.addStretch()
        head.addWidget(QPushButton("Export CSV", clicked=self.export))
        head.addWidget(QPushButton("Clear history", objectName="Danger", clicked=self.clear))
        lay.addLayout(head)

        f = QHBoxLayout()
        f.addWidget(QLabel("Product"))
        self.product = QComboBox(minimumWidth=150)
        f.addWidget(self.product)
        f.addWidget(QLabel("Result"))
        self.result = QComboBox()
        self.result.addItems(["All", "PASS", "FAIL"])
        f.addWidget(self.result)
        f.addWidget(QLabel("From"))
        self.d_from = QDateEdit(QDate.currentDate().addDays(-7), calendarPopup=True, displayFormat="yyyy-MM-dd")
        f.addWidget(self.d_from)
        f.addWidget(QLabel("To"))
        self.d_to = QDateEdit(QDate.currentDate(), calendarPopup=True, displayFormat="yyyy-MM-dd")
        f.addWidget(self.d_to)
        f.addWidget(QPushButton("Apply", objectName="Primary", clicked=self.refresh))
        f.addStretch()
        self.count = QLabel("", objectName="Muted")
        f.addWidget(self.count)
        lay.addLayout(f)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([c[1] for c in COLUMNS])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.doubleClicked.connect(self.open_row)
        lay.addWidget(self.table, 1)
        lay.addWidget(QLabel("Double-click a row to view the saved image and heatmap.", objectName="Muted"))

    def showEvent(self, e):
        super().showEvent(e)
        cur = self.product.currentText()
        self.product.clear()
        self.product.addItems(["All"] + self.history.products())
        self.product.setCurrentText(cur or "All")
        self.d_to.setDate(QDate.currentDate())
        self.refresh()

    def refresh(self):
        self.rows = self.history.query(
            product="" if self.product.currentText() in ("", "All") else self.product.currentText(),
            result="" if self.result.currentText() == "All" else self.result.currentText(),
            day_from=self.d_from.date().toString("yyyy-MM-dd"),
            day_to=self.d_to.date().toString("yyyy-MM-dd"))
        self.table.setRowCount(len(self.rows))
        for r, row in enumerate(self.rows):
            for c, (key, _) in enumerate(COLUMNS):
                v = row[key]
                if key == "score":
                    v = f"{v:.2f}"
                elif key == "inference_ms":
                    v = f"{v:.0f}"
                elif key == "image_path":
                    v = "yes" if v else "-"
                it = QTableWidgetItem("" if v is None else str(v))
                if key == "result":
                    it.setText(("✔ " if v == "PASS" else "✖ ") + v)
                    it.setForeground(QBrushColor(theme.PASS if v == "PASS" else theme.FAIL))
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        fails = sum(1 for r in self.rows if r["result"] == "FAIL")
        self.count.setText(f"{len(self.rows)} inspections · {fails} FAIL")

    def open_row(self, index):
        ImageDialog(self.rows[index.row()], self).exec()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export history", "inspections.csv", "CSV (*.csv)")
        if path:
            self.history.export_csv(self.rows, path)
            QMessageBox.information(self, "Exported", f"{len(self.rows)} rows exported to\n{path}")

    def clear(self):
        if QMessageBox.question(self, "Clear history", "Delete ALL inspection records? Saved images stay on disk.") == QMessageBox.Yes:
            self.history.clear()
            self.refresh()


def QBrushColor(hex_color: str):
    from PySide6.QtGui import QBrush, QColor
    return QBrush(QColor(hex_color))
