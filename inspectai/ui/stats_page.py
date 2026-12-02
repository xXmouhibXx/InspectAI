"""Production quality statistics."""

from __future__ import annotations

import time

from PySide6.QtWidgets import (
    QAbstractItemView, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..storage import History
from . import theme
from .widgets import DailyBarChart, KpiTile, card


class StatsPage(QWidget):
    def __init__(self, history: History):
        super().__init__()
        self.history = history
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(QLabel("Statistics", objectName="PageTitle"))
        head.addStretch()
        head.addWidget(QPushButton("Refresh", clicked=self.refresh))
        lay.addLayout(head)

        grid = QGridLayout()
        grid.setSpacing(12)
        self.t_today = KpiTile("Inspected today")
        self.t_rate_today = KpiTile("Defect rate today", theme.WARN)
        self.t_week = KpiTile("Inspected - last 7 days")
        self.t_rate_all = KpiTile("Defect rate - all time", theme.WARN)
        for i, t in enumerate((self.t_today, self.t_rate_today, self.t_week, self.t_rate_all)):
            grid.addWidget(t, 0, i)
        lay.addLayout(grid)

        chart_card, chart_lay = card("Pass / fail per day - last 14 days")
        self.chart = DailyBarChart()
        chart_lay.addWidget(self.chart)
        lay.addWidget(chart_card, 2)

        prod_card, prod_lay = card("By product")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Product", "Inspected", "Fail", "Defect rate", "Avg inference"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        prod_lay.addWidget(self.table)
        lay.addWidget(prod_card, 1)

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    def refresh(self):
        today = time.strftime("%Y-%m-%d")
        week = time.strftime("%Y-%m-%d", time.localtime(time.time() - 6 * 86400))
        t, w, a = self.history.totals(today), self.history.totals(week), self.history.totals()
        self.t_today.set(str(t["total"]), f"{t['pass']} pass · {t['fail']} fail")
        self.t_rate_today.set(f"{t['defect_rate']:.1f}%", f"{t['fail']} defective parts")
        self.t_week.set(str(w["total"]), f"{w['fail']} fail ({w['defect_rate']:.1f}%)")
        self.t_rate_all.set(f"{a['defect_rate']:.1f}%", f"{a['total']} inspections in total")
        self.chart.set_data(self.history.daily(14))
        rows = self.history.per_product()
        self.table.setRowCount(len(rows))
        for r, (name, n, fails, ms) in enumerate(rows):
            fails = fails or 0
            for c, v in enumerate([name, n, fails, f"{fails / n * 100:.1f}%" if n else "-", f"{ms or 0:.0f} ms"]):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))
