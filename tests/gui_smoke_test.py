"""Headless GUI test: loads a model, runs a simulated production line, screenshots every page.

    QT_QPA_PLATFORM=offscreen python tests/gui_smoke_test.py <test_folder> <out_dir>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QObject, QTimer, Slot
from PySide6.QtWidgets import QApplication

from inspectai.engine import list_images
from inspectai.ui.main_window import MainWindow
from inspectai.ui.theme import QSS

test_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
app = QApplication(sys.argv)
app.setStyle("Fusion")
app.setStyleSheet(QSS)
win = MainWindow()
if len(sys.argv) > 3:
    win.settings.sensitivity = float(sys.argv[3])
win.resize(1440, 860)
win.show()
insp = win.inspection
images = list_images(test_dir)
done = {"n": 0}


def on_result(r, overlay, src):
    done["n"] += 1
    print(f"  {src:28s} {r.label}  score={r.score:.2f}  {r.inference_ms:.0f} ms")
    if done["n"] == len(images):
        QTimer.singleShot(300, finish)


def start():
    assert insp.model_ready, "model not loaded"
    print(f"Model ready, inspecting {len(images)} images")
    for p in images:
        insp.queue.append((str(p), f"{p.parent.name}/{p.name}"))
    insp._pump()


def wait_model():
    if insp.model_ready:
        start()
    else:
        QTimer.singleShot(200, wait_model)


def finish():
    win.grab().save(str(out / "1_inspection.png"))
    for i, name in [(1, "2_products"), (2, "3_history"), (3, "4_statistics"), (4, "5_settings")]:
        win.nav.button(i).click()
        app.processEvents()
        win.grab().save(str(out / f"{name}.png"))
    print("Screenshots saved to", out)
    print("History rows:", len(win.history.query()))
    win.close()
    app.quit()


class Relay(QObject):  # lives in the GUI thread, so the slots run there
    @Slot(object, object, str)
    def result(self, r, overlay, src):
        on_result(r, overlay, src)

    @Slot(str)
    def error(self, m):
        print("ERROR:", m)


relay = Relay()
win.worker.result_ready.connect(relay.result)
win.worker.error.connect(relay.error)
QTimer.singleShot(200, wait_model)
QTimer.singleShot(120000, lambda: (print("TIMEOUT"), app.exit(1)))
sys.exit(app.exec())
