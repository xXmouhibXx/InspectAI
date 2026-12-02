"""Reusable widgets."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont, QPainterPath
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget, QToolTip, QSizePolicy

from . import theme


def np_to_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def card(title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame(objectName="Card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(14, 12, 14, 14)
    lay.setSpacing(8)
    if title:
        t = QLabel(title.upper(), objectName="CardTitle")
        t.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        lay.addWidget(t)
    return frame, lay


class ImageView(QLabel):
    """Shows an image scaled to fit, keeping aspect ratio."""

    def __init__(self, placeholder: str = "No image"):
        super().__init__()
        self._pix: QPixmap | None = None
        self._placeholder = placeholder
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet(f"background:{theme.BG}; border:1px solid {theme.BORDER}; border-radius:8px; color:{theme.TEXT_MUTED};")
        self.setText(placeholder)

    def set_array(self, rgb: np.ndarray | None) -> None:
        if rgb is None:
            self._pix = None
            self.setPixmap(QPixmap())
            self.setText(self._placeholder)
            return
        self._pix = QPixmap.fromImage(np_to_qimage(rgb))
        self._rescale()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size() * 0.98, Qt.KeepAspectRatio, Qt.SmoothTransformation))


class ResultBadge(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(110)
        self.set_state(None)

    def set_state(self, label: str | None):
        if label == "PASS":
            bg, text = theme.PASS, "✔  PASS"
        elif label == "FAIL":
            bg, text = theme.FAIL, "✖  FAIL"
        else:
            bg, text = theme.PANEL_2, "WAITING"
        self.setText(text)
        self.setStyleSheet(f"background:{bg}; color:white; border-radius:10px; font-size:38px; font-weight:800; letter-spacing:2px;")


class KpiTile(QFrame):
    def __init__(self, title: str, color: str = theme.TEXT):
        super().__init__(objectName="Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 14)
        self.title = QLabel(title.upper(), objectName="CardTitle")
        self.value = QLabel("0")
        self.value.setStyleSheet(f"font-size:30px; font-weight:700; color:{color};")
        self.sub = QLabel("", objectName="Muted")
        for w in (self.title, self.value, self.sub):
            lay.addWidget(w)

    def set(self, value: str, sub: str = ""):
        self.value.setText(value)
        self.sub.setText(sub)


class DailyBarChart(QWidget):
    """Stacked PASS/FAIL bars per day, with legend and hover tooltip."""

    def __init__(self):
        super().__init__()
        self.data: list[tuple[str, int, int]] = []
        self.setMinimumHeight(260)
        self.setMouseTracking(True)
        self._bars: list[tuple[QRectF, str]] = []

    def set_data(self, data: list[tuple[str, int, int]]):
        self.data = data
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        left, right, top, bottom = 44, 12, 34, 30
        pw, ph = w - left - right, h - top - bottom
        muted = QColor(theme.TEXT_MUTED)

        # Legend (top-left), identity never by colour alone: label + swatch
        p.setFont(QFont(self.font().family(), 9))
        x = left
        for name, col in (("Pass", theme.PASS), ("Fail", theme.FAIL)):
            p.setBrush(QColor(col)); p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(x, 10, 12, 12), 3, 3)
            p.setPen(QColor(theme.TEXT)); p.drawText(QPointF(x + 18, 21), name)
            x += 70

        if not self.data:
            p.setPen(muted); p.drawText(self.rect(), Qt.AlignCenter, "No data yet")
            return
        vmax = max(1, max(a + b for _, a, b in self.data))
        step = _nice_step(vmax)
        ymax = step * int(np.ceil(vmax / step))

        # Grid + y labels (recessive)
        for v in range(0, ymax + 1, step):
            y = top + ph - ph * v / ymax
            p.setPen(QPen(QColor(theme.BORDER), 1))
            p.drawLine(QPointF(left, y), QPointF(w - right, y))
            p.setPen(muted)
            p.drawText(QRectF(0, y - 8, left - 8, 16), Qt.AlignRight | Qt.AlignVCenter, str(v))

        n = len(self.data)
        slot = pw / n
        bw = min(34.0, slot * 0.6)
        self._bars = []
        for i, (day, ok, ko) in enumerate(self.data):
            cx = left + slot * (i + 0.5)
            base = top + ph
            h_ok, h_ko = ph * ok / ymax, ph * ko / ymax
            gap = 2 if ok and ko else 0
            if ok:
                _bar(p, QRectF(cx - bw / 2, base - h_ok, bw, h_ok), theme.PASS, top_round=not ko)
            if ko:
                _bar(p, QRectF(cx - bw / 2, base - h_ok - gap - h_ko, bw, h_ko), theme.FAIL, top_round=True)
            hit = QRectF(cx - slot / 2, top, slot, ph)
            rate = f"{ko / (ok + ko) * 100:.1f}%" if ok + ko else "-"
            self._bars.append((hit, f"<b>{day}</b><br>Pass: {ok}<br>Fail: {ko}<br>Defect rate: {rate}"))
            if n <= 14 or i % 2 == 0:
                p.setPen(muted)
                p.drawText(QRectF(cx - slot, base + 6, 2 * slot, 18), Qt.AlignHCenter, day[5:])

    def mouseMoveEvent(self, e):
        for rect, tip in self._bars:
            if rect.contains(e.position()):
                QToolTip.showText(e.globalPosition().toPoint(), tip, self)
                return
        QToolTip.hideText()


def _bar(p: QPainter, r: QRectF, color: str, top_round: bool):
    """Bar anchored to the baseline: rounded data-end on top, square base."""
    rad = min(4.0, r.width() / 2, r.height())
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.setClipRect(r)
    if top_round:
        p.drawRoundedRect(QRectF(r.x(), r.y(), r.width(), r.height() + rad), rad, rad)
    else:
        p.drawRect(r)
    p.restore()


def _nice_step(vmax: int) -> int:
    for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
        if vmax / s <= 5:
            return s
    return 10000
