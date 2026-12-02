"""Settings, model files and inspection history (SQLite)."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import time
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import numpy as np
from PIL import Image


def data_dir() -> Path:
    d = Path(os.environ.get("INSPECTAI_HOME", Path.home() / "InspectAI"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir() -> Path:
    d = data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_models() -> list[Path]:
    return sorted(models_dir().glob("*.pt"))


def model_meta(path: Path) -> dict:
    js = path.with_suffix(".json")
    try:
        return json.loads(js.read_text())
    except Exception:
        return {"name": path.stem}


# --------------------------------------------------------------------------- #
@dataclass
class Settings:
    sensitivity: float = 1.0          # 0.5 tolerant ... 2.0 strict
    save_images: str = "fail"         # "all" | "fail" | "none"
    camera_index: int = 0
    auto_interval: float = 1.0        # seconds between automatic inspections
    device: str = "auto"              # "auto" | "cpu" | "gpu"
    last_model: str = ""
    operator: str = ""
    station: str = "Line 1"

    @classmethod
    def load(cls) -> "Settings":
        p = data_dir() / "settings.json"
        if p.exists():
            try:
                raw = json.loads(p.read_text())
                valid = {f.name for f in fields(cls)}
                return cls(**{k: v for k, v in raw.items() if k in valid})
            except Exception:
                pass
        return cls()

    def save(self) -> None:
        (data_dir() / "settings.json").write_text(json.dumps(asdict(self), indent=2))


# --------------------------------------------------------------------------- #
class History:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS inspections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        day TEXT NOT NULL,
        product TEXT NOT NULL,
        station TEXT,
        operator TEXT,
        source TEXT,
        result TEXT NOT NULL,
        score REAL,
        raw_score REAL,
        threshold REAL,
        inference_ms REAL,
        image_path TEXT,
        heatmap_path TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_day ON inspections(day);
    """

    def __init__(self, path: Path | None = None):
        self.path = path or data_dir() / "inspections.db"
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(self.SCHEMA)

    def add(self, *, product, result, settings: Settings, source: str = "",
            image: np.ndarray | None = None, heatmap: np.ndarray | None = None) -> int:
        now = time.localtime()
        ts, day = time.strftime("%Y-%m-%d %H:%M:%S", now), time.strftime("%Y-%m-%d", now)
        img_path = heat_path = None
        keep = settings.save_images == "all" or (settings.save_images == "fail" and result.is_defect)
        if keep and image is not None:
            folder = data_dir() / "images" / day
            folder.mkdir(parents=True, exist_ok=True)
            stem = time.strftime("%H%M%S", now) + f"_{int(time.time() * 1000) % 1000:03d}_{product}_{result.label}"
            img_path = str(folder / f"{stem}.jpg")
            Image.fromarray(image).save(img_path, quality=92)
            if heatmap is not None:
                heat_path = str(folder / f"{stem}_heatmap.jpg")
                Image.fromarray(heatmap).save(heat_path, quality=92)
        cur = self.conn.execute(
            "INSERT INTO inspections (ts, day, product, station, operator, source, result, score, raw_score,"
            " threshold, inference_ms, image_path, heatmap_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts, day, product, settings.station, settings.operator, source, result.label, result.score,
             result.raw_score, result.threshold, result.inference_ms, img_path, heat_path))
        self.conn.commit()
        return cur.lastrowid

    def query(self, product: str = "", result: str = "", day_from: str = "", day_to: str = "",
              limit: int = 5000) -> list[sqlite3.Row]:
        sql, args = "SELECT * FROM inspections WHERE 1=1", []
        if product:
            sql += " AND product = ?"; args.append(product)
        if result:
            sql += " AND result = ?"; args.append(result)
        if day_from:
            sql += " AND day >= ?"; args.append(day_from)
        if day_to:
            sql += " AND day <= ?"; args.append(day_to)
        sql += " ORDER BY id DESC LIMIT ?"; args.append(limit)
        return self.conn.execute(sql, args).fetchall()

    def products(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT product FROM inspections ORDER BY product")]

    def totals(self, day_from: str = "") -> dict:
        sql = "SELECT result, COUNT(*) FROM inspections"
        args = []
        if day_from:
            sql += " WHERE day >= ?"; args.append(day_from)
        sql += " GROUP BY result"
        counts = dict(self.conn.execute(sql, args).fetchall())
        p, f = counts.get("PASS", 0), counts.get("FAIL", 0)
        return {"total": p + f, "pass": p, "fail": f, "defect_rate": (f / (p + f) * 100) if p + f else 0.0}

    def daily(self, days: int = 14) -> list[tuple[str, int, int]]:
        out = []
        for i in range(days - 1, -1, -1):
            d = time.strftime("%Y-%m-%d", time.localtime(time.time() - i * 86400))
            row = self.conn.execute(
                "SELECT SUM(result='PASS'), SUM(result='FAIL') FROM inspections WHERE day = ?", (d,)).fetchone()
            out.append((d, row[0] or 0, row[1] or 0))
        return out

    def per_product(self) -> list[tuple]:
        return self.conn.execute(
            "SELECT product, COUNT(*), SUM(result='FAIL'), AVG(inference_ms) FROM inspections "
            "GROUP BY product ORDER BY COUNT(*) DESC").fetchall()

    def export_csv(self, rows: list[sqlite3.Row], path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if rows:
                w.writerow(rows[0].keys())
                for r in rows:
                    w.writerow(list(r))

    def clear(self) -> None:
        self.conn.execute("DELETE FROM inspections")
        self.conn.commit()
