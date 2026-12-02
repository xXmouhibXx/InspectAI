"""Main operator screen: live camera / images -> PASS / FAIL with heatmap."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from ..engine import list_images
from ..storage import History, Settings, list_models, model_meta
from . import theme
from .widgets import ImageView, ResultBadge, card

SRC_CAMERA, SRC_FILES, SRC_FOLDER = "Camera", "Image files", "Folder (production line simulation)"


class InspectionPage(QWidget):
    request_load = Signal(str, str)              # model path, device
    request_inspect = Signal(object, float, str)  # image, sensitivity, source
    status = Signal(str)

    def __init__(self, settings: Settings, history: History):
        super().__init__()
        self.settings, self.history = settings, history
        self.model_ready = False
        self.busy = False
        self.cap: cv2.VideoCapture | None = None
        self.last_frame: np.ndarray | None = None
        self.queue: deque = deque()
        self.folder_images: list[Path] = []
        self.folder_pos = 0
        self.session = {"total": 0, "pass": 0, "fail": 0}

        self.frame_timer = QTimer(self, interval=33, timeout=self._grab_frame)
        self.auto_timer = QTimer(self, timeout=self._auto_tick)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        head = QHBoxLayout()
        head.addWidget(QLabel("Inspection", objectName="PageTitle"))
        head.addStretch()
        self.model_info = QLabel("", objectName="Muted")
        head.addWidget(self.model_info)
        root.addLayout(head)

        # ---- control bar ----
        bar_card, bar = card()
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(QLabel("Product"))
        self.product = QComboBox(minimumWidth=170)
        self.product.currentIndexChanged.connect(self._product_changed)
        row.addWidget(self.product)
        row.addSpacing(12)
        row.addWidget(QLabel("Source"))
        self.source = QComboBox(minimumWidth=250)
        self.source.addItems([SRC_CAMERA, SRC_FILES, SRC_FOLDER])
        self.source.currentTextChanged.connect(self._source_changed)
        row.addWidget(self.source)
        self.auto = QCheckBox("Auto-inspect every")
        self.auto.setChecked(True)
        row.addWidget(self.auto)
        self.interval = QDoubleSpinBox(minimum=0.2, maximum=60, singleStep=0.5, suffix=" s")
        self.interval.setValue(settings.auto_interval)
        row.addWidget(self.interval)
        row.addStretch()
        self.start_btn = QPushButton("▶  Start", objectName="Primary", clicked=self.toggle_run)
        self.start_btn.setMinimumWidth(120)
        row.addWidget(self.start_btn)
        self.inspect_btn = QPushButton("Inspect now  [Space]", clicked=self.inspect_now)
        row.addWidget(self.inspect_btn)
        bar.addLayout(row)
        root.addWidget(bar_card)

        # ---- body ----
        body = QGridLayout()
        body.setSpacing(12)
        in_card, in_lay = card("Input")
        self.input_view = ImageView("Press Start (camera / folder)\nor choose image files")
        in_lay.addWidget(self.input_view, 1)
        out_card, out_lay = card("Result - defect heatmap")
        self.output_view = ImageView("The analysed image with the defect\nheatmap appears here")
        out_lay.addWidget(self.output_view, 1)
        legend = QLabel(f"<span style='color:#4a7dff'>■</span> normal &nbsp; "
                        f"<span style='color:#f0e040'>■</span> near limit &nbsp; "
                        f"<span style='color:#ff3030'>■</span> defect (outlined in red)")
        legend.setObjectName("Muted")
        out_lay.addWidget(legend)
        body.addWidget(in_card, 0, 0)
        body.addWidget(out_card, 0, 1)

        side = QVBoxLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(12)
        res_card, res_lay = card("Decision")
        self.badge = ResultBadge()
        res_lay.addWidget(self.badge)
        self.score_bar = QProgressBar(maximum=100, textVisible=False)
        self.score_bar.setFixedHeight(14)
        res_lay.addWidget(self.score_bar)
        scale = QHBoxLayout()
        for t, a in (("normal", Qt.AlignLeft), ("limit", Qt.AlignCenter), ("defect", Qt.AlignRight)):
            l = QLabel(t, objectName="Muted"); l.setAlignment(a); scale.addWidget(l)
        res_lay.addLayout(scale)
        self.details = QLabel("-", objectName="Muted")
        self.details.setWordWrap(True)
        res_lay.addWidget(self.details)
        side.addWidget(res_card)

        cnt_card, cnt_lay = card("This session")
        grid = QGridLayout()
        self.cnt_labels = {}
        for i, (key, title, col) in enumerate((("total", "Inspected", theme.TEXT), ("pass", "Pass", theme.PASS),
                                               ("fail", "Fail", theme.FAIL), ("rate", "Defect rate", theme.WARN))):
            v = QLabel("0"); v.setStyleSheet(f"font-size:24px; font-weight:700; color:{col};")
            grid.addWidget(QLabel(title, objectName="Muted"), (i // 2) * 2, i % 2)
            grid.addWidget(v, (i // 2) * 2 + 1, i % 2)
            self.cnt_labels[key] = v
        cnt_lay.addLayout(grid)
        cnt_lay.addWidget(QPushButton("Reset counters", clicked=self.reset_counters))
        side.addWidget(cnt_card)
        side.addStretch()
        side_w = QWidget(); side_w.setLayout(side); side_w.setFixedWidth(300)
        body.addWidget(side_w, 0, 2)
        body.setColumnStretch(0, 1)
        body.setColumnStretch(1, 1)
        root.addLayout(body, 1)

        self.refresh_models()
        self._source_changed(self.source.currentText())

    # ------------------------------------------------------------------ models
    def refresh_models(self, select: str | None = None):
        current = select or self.product.currentData() or self.settings.last_model
        self.product.blockSignals(True)
        self.product.clear()
        for p in list_models():
            self.product.addItem(model_meta(p).get("name", p.stem), str(p))
        self.product.blockSignals(False)
        if self.product.count() == 0:
            self.model_ready = False
            self.model_info.setText("No product trained yet - go to Products ▸ Train new product")
            self._update_buttons()
            return
        idx = max(0, self.product.findData(current)) if current else 0
        self.product.blockSignals(True)
        self.product.setCurrentIndex(idx)
        self.product.blockSignals(False)
        self._product_changed()

    def _product_changed(self, *_):
        path = self.product.currentData()
        if not path:
            return
        self.model_ready = False
        self._update_buttons()
        self.model_info.setText("Loading model…")
        self.status.emit(f"Loading model {Path(path).stem}…")
        self.request_load.emit(path, self.settings.device)
        self.settings.last_model = path
        self.settings.save()

    def on_model_loaded(self, name: str, info: dict):
        self.model_ready = True
        self.model_info.setText(f"Model: <b>{name}</b> · trained on {info['n_train_images']} good images · {info['created']}")
        self.status.emit(f"Model '{name}' ready")
        self._update_buttons()

    def reload_current(self):
        self._product_changed()

    # ------------------------------------------------------------------ sources
    def _source_changed(self, src: str):
        self.stop()
        self.start_btn.setText("📂  Open images…" if src == SRC_FILES else "▶  Start")
        self.auto.setEnabled(src != SRC_FILES)
        self.interval.setEnabled(src != SRC_FILES)
        self._update_buttons()

    def running(self) -> bool:
        return self.frame_timer.isActive() or self.auto_timer.isActive()

    def toggle_run(self):
        src = self.source.currentText()
        if src == SRC_FILES:
            files, _ = QFileDialog.getOpenFileNames(self, "Choose images to inspect", "",
                                                    "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
            for f in files:
                self.queue.append((f, Path(f).name))
            self._pump()
            return
        if self.running():
            self.stop()
            return
        if src == SRC_CAMERA:
            self.cap = cv2.VideoCapture(self.settings.camera_index)
            if not self.cap.isOpened():
                self.cap = None
                self.status.emit(f"Camera {self.settings.camera_index} not found. Check Settings ▸ Camera index.")
                return
            self.frame_timer.start()
        else:
            folder = QFileDialog.getExistingDirectory(self, "Folder of images to play like a production line")
            if not folder:
                return
            self.folder_images = list_images(folder)
            self.folder_pos = 0
            if not self.folder_images:
                self.status.emit("No images found in that folder.")
                return
            self.status.emit(f"Production line simulation: {len(self.folder_images)} images")
        if self.auto.isChecked() or src == SRC_FOLDER:
            self.auto_timer.start(int(self.interval.value() * 1000))
            if src == SRC_FOLDER:
                self._auto_tick()
        self.start_btn.setText("■  Stop")
        self._update_buttons()

    def stop(self):
        self.frame_timer.stop()
        self.auto_timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.source.currentText() != SRC_FILES:
            self.start_btn.setText("▶  Start")
        self._update_buttons()

    def _grab_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            self.last_frame = frame
            self.input_view.set_array(frame[..., ::-1])

    def _auto_tick(self):
        self.auto_timer.setInterval(int(self.interval.value() * 1000))
        if self.source.currentText() == SRC_CAMERA:
            if self.busy:   # skip this tick rather than piling up frames
                return
            self.inspect_now()
        else:
            if self.busy or self.queue:
                return
            if self.folder_pos >= len(self.folder_images):
                self.stop()
                self.status.emit("Production line simulation finished.")
                return
            p = self.folder_images[self.folder_pos]
            self.folder_pos += 1
            self.queue.append((str(p), f"{p.parent.name}/{p.name}"))
            self._pump()

    def inspect_now(self):
        if not self.model_ready:
            return
        if self.source.currentText() == SRC_CAMERA:
            if self.last_frame is None:
                self.status.emit("No camera frame yet - press Start first.")
                return
            self.queue.append((self.last_frame.copy(), f"camera {self.settings.camera_index}"))
        elif self.source.currentText() == SRC_FOLDER and self.folder_images:
            self._auto_tick()
            return
        self._pump()

    def _pump(self):
        if self.busy or not self.queue or not self.model_ready:
            return
        image, src = self.queue.popleft()
        if isinstance(image, str):
            show = cv2.imread(image)
            if show is None:
                self.status.emit(f"Cannot read {image}")
                self._pump()
                return
            self.input_view.set_array(show[..., ::-1])
            image = show
        self.busy = True
        self.request_inspect.emit(image, float(self.settings.sensitivity), src)

    # ------------------------------------------------------------------ results
    def on_result(self, r, overlay, source: str):
        self.busy = False
        self.output_view.set_array(overlay)
        self.badge.set_state(r.label)
        self.score_bar.setValue(int(r.score * 100))
        col = theme.FAIL if r.is_defect else theme.PASS
        self.score_bar.setStyleSheet(f"QProgressBar::chunk {{ background:{col}; border-radius:5px; }}")
        self.details.setText(
            f"Anomaly score: <b>{r.score:.2f}</b> (limit 0.50)<br>"
            f"Inference: {r.inference_ms:.0f} ms<br>Source: {source}")
        self.session["total"] += 1
        self.session["fail" if r.is_defect else "pass"] += 1
        self._show_counters()
        name = self.product.currentText()
        try:
            self.history.add(product=name, result=r, settings=self.settings, source=source,
                             image=r.image, heatmap=overlay)
        except Exception as e:  # noqa: BLE001
            self.status.emit(f"Could not save to history: {e}")
        self.status.emit(f"{source}: {r.label} (score {r.score:.2f}, {r.inference_ms:.0f} ms)")
        self._pump()

    def on_error(self, msg: str):
        self.busy = False
        self.status.emit(msg)
        if "load model" in msg:
            self.model_info.setText(msg)
        self._pump()

    def reset_counters(self):
        self.session = {"total": 0, "pass": 0, "fail": 0}
        self._show_counters()

    def _show_counters(self):
        s = self.session
        self.cnt_labels["total"].setText(str(s["total"]))
        self.cnt_labels["pass"].setText(str(s["pass"]))
        self.cnt_labels["fail"].setText(str(s["fail"]))
        self.cnt_labels["rate"].setText(f"{s['fail'] / s['total'] * 100:.1f}%" if s["total"] else "0%")

    def _update_buttons(self):
        self.inspect_btn.setEnabled(self.model_ready and self.source.currentText() != SRC_FILES)
        self.start_btn.setEnabled(self.model_ready or self.running())

    def shutdown(self):
        self.stop()
