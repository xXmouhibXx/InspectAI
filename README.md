# InspectAI - Visual Quality Inspection for Industry

A desktop application that detects defective products from a camera or images using
**unsupervised anomaly detection (PatchCore)**. It learns only from photos of **good**
parts, so a factory doesn't need to collect or label defect images. It flags any part
that looks different and shows **where** the defect is with a heatmap.

![Inspection screen](docs/screenshots/1_inspection.png)

## Features

- **PASS / FAIL in real time** from a USB/industrial camera, image files, or a folder played back like a production line
- **Defect heatmap**: highlights the defect area and outlines it in red
- **Teach a new product in minutes** from a folder of good images, straight from the app (no coding)
- **Automatic threshold calibration** on held-out good images, plus a sensitivity slider for operators
- **Inspection history** (SQLite): filters, saved images of rejected parts, CSV export
- **Statistics dashboard**: daily pass/fail, defect rate, per-product breakdown
- Runs on a normal **CPU** (~150 ms per image) or uses an NVIDIA GPU automatically
- Command-line tools for training and evaluation (AUROC, accuracy, recall, false alarms)

| Inspection | Products | Statistics | History |
|---|---|---|---|
| ![](docs/screenshots/1_inspection.png) | ![](docs/screenshots/2_products.png) | ![](docs/screenshots/4_statistics.png) | ![](docs/screenshots/3_history.png) |

## How it works

```
 TRAINING (good images only)                      INSPECTION (every new part)
 ┌──────────────┐   Wide-ResNet-50   ┌─────────┐   ┌───────────┐   compare each patch   ┌───────────┐
 │ good images  │ ─► layer2+layer3 ─►│ patch   │   │ new image │ ─► with its nearest  ─►│ heatmap + │
 └──────────────┘    features        │ features│   └───────────┘    normal patch        │ score     │
                                     └────┬────┘                                        └─────┬─────┘
                              greedy coreset (1-10%)                              score > threshold ?
                                     ┌────▼────┐                                        PASS / FAIL
                                     │ memory  │
                                     │  bank   │  + threshold calibrated on held-out good images
                                     └─────────┘
```

1. A CNN pretrained on ImageNet turns every small patch of an image into a feature vector.
2. Features from good images are collected, and a representative subset (the *memory bank*) is kept.
3. At inspection time, each patch is compared with its nearest neighbour in the memory bank.
   A large distance means the patch looks abnormal. The distances form the heatmap and the maximum is the anomaly score.
4. The threshold is set automatically (mean + 3σ of scores on good images the model didn't train on).

Based on *Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022*, implemented from scratch in PyTorch (see `inspectai/engine.py`).

## Installation

Python 3.10-3.13.

```bash
git clone https://github.com/xXmouhibXx/InspectAI.git
cd InspectAI
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

For an NVIDIA GPU, install PyTorch with CUDA first (see pytorch.org → "Get started"), then the rest of `requirements.txt`.

The first time you train, the app downloads the pretrained Wide-ResNet-50 weights (~130 MB) once.

## Get the dataset (MVTec AD)

MVTec AD is the standard benchmark for industrial inspection: 15 product types (screw, bottle,
cable, metal nut, transistor, wood, leather…) with real defects.

1. Go to the official MVTec AD page (search "MVTec AD dataset download" on mvtec.com), fill in the short form and download.
   Copies of it are also on Kaggle (search "mvtec ad").
2. Extract it into `datasets/mvtec_ad/` so you have e.g. `datasets/mvtec_ad/screw/train/good/`.

License: MVTec AD is CC BY-NC-SA 4.0 (non-commercial). Fine for research and portfolio use.
For a real factory, train on the factory's own images.

## Quick start

### In the app (no code)
1. **Products ▸ Train new product** → name it `screw`, choose `datasets/mvtec_ad/screw/train/good`, click *Start training*.
2. **Inspection** → Source: *Folder (production line simulation)* → *Start* → choose `datasets/mvtec_ad/screw/test`.
   Watch every part get a PASS/FAIL decision and heatmap.
3. Plug in a webcam, select *Camera* and press **Space** to inspect the current frame (or enable auto-inspect).

### From the command line
```bash
python train.py --name screw --images datasets/mvtec_ad/screw/train/good
python evaluate.py --model ~/InspectAI/models/screw.pt --test datasets/mvtec_ad/screw/test --save-examples reports/screw
```
`evaluate.py` prints image-level AUROC, accuracy, defects caught, false alarms and speed, and saves example heatmaps.
If you have a few labelled defect images, `--apply-best-threshold` stores the threshold that best separates good from defective parts.

## Results

Run `evaluate.py` per category and fill this table (these are your own measured numbers):

| Category | Image AUROC | Accuracy | Defects caught | False alarms | ms / image (CPU) |
|---|---|---|---|---|---|
| bottle | | | | | |
| screw | | | | | |
| metal_nut | | | | | |
| … | | | | | |

For reference, the original PatchCore paper reports ~99% average image AUROC on MVTec AD.

## Using it on a real line

- Fix the camera position, distance and **lighting**. Consistency matters more than resolution.
- Capture 100-300 photos of good parts in production conditions and train a product.
- Tune the **sensitivity** in Settings: higher catches more defects, lower reduces false rejections.
- Choose whether to save images of all parts or only rejected ones (Settings ▸ Images).
- Data (models, history database, images) lives in `~/InspectAI` (set `INSPECTAI_HOME` to change it).

## Build a Windows .exe

```bash
pip install pyinstaller
pyinstaller --noconfirm --windowed --name InspectAI --collect-submodules torchvision app.py
```
The app is in `dist/InspectAI/`. For PCs without internet, copy the cached backbone weights
(`%USERPROFILE%\.cache\torch\hub\checkpoints\wide_resnet50_2-*.pth`) to the same path on the target PC.

## Project structure

```
InspectAI/
├── app.py                    # desktop app entry point
├── train.py / evaluate.py    # CLI training and benchmarking
├── inspectai/
│   ├── engine.py             # PatchCore: features, coreset, threshold, heatmap
│   ├── storage.py            # settings, model files, SQLite history
│   └── ui/                   # PySide6 interface (inspection, products, history, stats, settings)
└── tests/
    ├── make_synthetic_dataset.py
    └── gui_smoke_test.py     # headless end-to-end GUI test
```

## Roadmap

- ONNX / OpenVINO export for faster CPU inference
- Industrial camera SDKs (Basler, Hikvision) and PLC/Modbus signal to eject rejected parts
- Pixel-level evaluation (PRO / pixel AUROC) and multi-camera stations

## Author

**Mouhib Hermi** - Software Engineer (Full-stack + AI) · [Portfolio](https://hemouhib.netlify.app/) · [LinkedIn](https://www.linkedin.com/in/mouhib-hermi-200b42274/)
