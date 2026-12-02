"""Background workers so the interface never freezes."""

from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..engine import InspectionModel, heatmap_overlay, pick_device


class InferenceWorker(QObject):
    """Lives in its own QThread; owns the loaded model."""

    model_loaded = Signal(str, dict)          # name, info
    result_ready = Signal(object, object, str)  # InspectionResult, overlay ndarray, source
    error = Signal(str)

    def __init__(self):
        super().__init__()
        self.model: InspectionModel | None = None

    @Slot(str, str)
    def load_model(self, path: str, device: str):
        try:
            self.model = InspectionModel.load(path, pick_device(device))
            self.model.predict(self.model_warmup_image())  # warm-up so the first real inspection is fast
            self.model_loaded.emit(self.model.info.name, self.model.info.__dict__)
        except Exception as e:  # noqa: BLE001
            self.model = None
            self.error.emit(f"Could not load model: {e}")

    def model_warmup_image(self):
        import numpy as np
        s = self.model.info.image_size
        return np.zeros((s, s, 3), dtype=np.uint8)

    @Slot(object, float, str)
    def inspect(self, image, sensitivity: float, source: str):
        if self.model is None:
            self.error.emit("No product model loaded. Train or select a product first.")
            return
        try:
            r = self.model.predict(image, sensitivity=sensitivity)
            self.result_ready.emit(r, heatmap_overlay(r), source)
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"Inspection failed on {source}: {e}")


class TrainThread(QThread):
    progress = Signal(float, str)
    finished_ok = Signal(str)   # saved path
    failed = Signal(str)

    def __init__(self, name: str, images: list[Path], quality: str, device: str, out_path: Path):
        super().__init__()
        self.name, self.images, self.quality, self.device, self.out_path = name, images, quality, device, out_path

    def run(self):
        try:
            model = InspectionModel.train(
                self.name, self.images, quality=self.quality, device=pick_device(self.device),
                progress=lambda f, m: self.progress.emit(f, m))
            model.save(self.out_path)
            self.finished_ok.emit(str(self.out_path))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{e}\n\n{traceback.format_exc(limit=3)}")
