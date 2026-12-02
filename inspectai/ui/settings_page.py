"""Application settings."""

from __future__ import annotations

import cv2
import torch
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)

from ..storage import Settings, data_dir
from .widgets import card


class SettingsPage(QWidget):
    changed = Signal(bool)  # True if the model must be reloaded (device changed)

    def __init__(self, settings: Settings):
        super().__init__()
        self.s = settings
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)
        lay.addWidget(QLabel("Settings", objectName="PageTitle"))

        c1, l1 = card("Decision")
        f1 = QFormLayout()
        row = QHBoxLayout()
        self.sens = QSlider(Qt.Horizontal, minimum=50, maximum=200, singleStep=5)
        self.sens.setValue(int(settings.sensitivity * 100))
        self.sens_label = QLabel()
        self.sens.valueChanged.connect(self._sens_text)
        row.addWidget(QLabel("Tolerant", objectName="Muted"))
        row.addWidget(self.sens, 1)
        row.addWidget(QLabel("Strict", objectName="Muted"))
        row.addWidget(self.sens_label)
        f1.addRow("Sensitivity", row)
        hint = QLabel("100% = threshold calibrated automatically during training. Increase if defects are missed, "
                      "decrease if good parts are rejected.", objectName="Muted")
        hint.setWordWrap(True)
        f1.addRow("", hint)
        l1.addLayout(f1)
        lay.addWidget(c1)

        c2, l2 = card("Station")
        f2 = QFormLayout()
        self.station = QLineEdit(settings.station)
        self.operator = QLineEdit(settings.operator, placeholderText="optional")
        cam_row = QHBoxLayout()
        self.camera = QSpinBox(minimum=0, maximum=10, value=settings.camera_index)
        cam_row.addWidget(self.camera)
        cam_row.addWidget(QPushButton("Test camera", clicked=self._test_camera))
        self.cam_status = QLabel("", objectName="Muted")
        cam_row.addWidget(self.cam_status, 1)
        self.interval = QDoubleSpinBox(minimum=0.2, maximum=60, singleStep=0.5, suffix=" s", value=settings.auto_interval)
        for w in (self.station, self.operator):
            w.setMaximumWidth(360)
        self.interval.setMaximumWidth(160)
        f2.addRow("Station / line name", self.station)
        f2.addRow("Operator", self.operator)
        f2.addRow("Camera index", cam_row)
        f2.addRow("Default auto-inspect interval", self.interval)
        l2.addLayout(f2)
        lay.addWidget(c2)

        c3, l3 = card("Storage & hardware")
        f3 = QFormLayout()
        self.save_images = QComboBox()
        for k, v in (("fail", "Save images of FAIL parts only"), ("all", "Save all images"), ("none", "Don't save images")):
            self.save_images.addItem(v, k)
        self.save_images.setCurrentIndex(self.save_images.findData(settings.save_images))
        self.device = QComboBox()
        for k, v in (("auto", "Automatic (GPU if available)"), ("cpu", "CPU"), ("gpu", "GPU (NVIDIA CUDA)")):
            self.device.addItem(v, k)
        self.device.setCurrentIndex(self.device.findData(settings.device))
        self.save_images.setMaximumWidth(360)
        self.device.setMaximumWidth(360)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU detected"
        f3.addRow("Images", self.save_images)
        f3.addRow("Compute device", self.device)
        f3.addRow("", QLabel(gpu, objectName="Muted"))
        dr = QHBoxLayout()
        dr.addWidget(QLabel(str(data_dir())))
        dr.addWidget(QPushButton("Open", clicked=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_dir())))))
        dr.addStretch()
        f3.addRow("Data folder", dr)
        l3.addLayout(f3)
        lay.addWidget(c3)

        b = QHBoxLayout()
        b.addStretch()
        self.saved = QLabel("", objectName="Muted")
        b.addWidget(self.saved)
        b.addWidget(QPushButton("Save settings", objectName="Primary", clicked=self.save))
        lay.addLayout(b)
        lay.addStretch()
        self._sens_text(self.sens.value())

    def _sens_text(self, v: int):
        self.sens_label.setText(f"<b>{v}%</b>")
        self.saved.setText("")

    def _test_camera(self):
        cap = cv2.VideoCapture(self.camera.value())
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        self.cam_status.setText("✔ camera works" if ok else "✖ no camera at this index")

    def save(self):
        old_device = self.s.device
        self.s.sensitivity = self.sens.value() / 100
        self.s.station = self.station.text().strip() or "Line 1"
        self.s.operator = self.operator.text().strip()
        self.s.camera_index = self.camera.value()
        self.s.auto_interval = self.interval.value()
        self.s.save_images = self.save_images.currentData()
        self.s.device = self.device.currentData()
        self.s.save()
        self.saved.setText("✔ Saved")
        self.changed.emit(old_device != self.s.device)
