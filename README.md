# Bronchoscopic Image Classification (BI2K-3 CNN)

Transfer-learning CNN pipeline for 3-class white-light bronchoscopic image classification on the **BI2K-3** dataset:

- **Class `0`**: Normal airway mucosa (1,350 images)
- **Class `1`**: Benign lesion (600 images)
- **Class `2`**: Malignant lesion (950 images)

> **Important disclaimer:** This project is for research and educational prototyping only and is **not** a certified medical diagnostic tool.

## Key Engineering Features

- **Zero Patient Data Leakage:** In BI2K-3, patient/case subdirectories overlap between Normal (`0`) and Benign/Malignant (`1`, `2`). `src/data.py` performs **patient-grouped stratified splitting** (`train` 70% / `val` 15% / `test` 15%) so every image from a given patient ID stays in a single split.
- **Pretrained CNN Transfer Learning:** Uses `timm` backbones (default: `efficientnet_b0`; also supports `densenet121`, `resnet18`, `resnet34`, `resnet50`, `convnext_tiny`, `mobilenetv3_large_100`).
- **Two-Stage Training:**
  1. **Head Warmup:** Freezes the pretrained backbone and trains the classification head.
  2. **Differential Fine-Tuning:** Unfreezes the backbone with lower backbone LR, cosine annealing, class-weighted cross-entropy (to handle 1350 / 600 / 950 imbalance), label smoothing, and early stopping on validation Macro F1.
- **Medical Evaluation & Explainability:** Outputs Accuracy, Macro F1, Weighted F1, One-vs-Rest ROC-AUC, confusion matrix plot, ROC curves, training curves, and **Grad-CAM** heatmap overlays.
- **CLI & Local Web Demo:** Run predictions from the terminal (`predict.py`) or launch a local browser UI (`app.py`).

## Project Structure

```text
bronchos_proj/
├── configs/
│   └── default.yaml         # Dataset, model, and training hyperparameters
├── src/
│   ├── config.py            # YAML config loader and path resolution
│   ├── data.py              # Dataset scanner, patient-disjoint splitter, transforms
│   ├── model.py             # Pretrained timm CNN builder and freeze/unfreeze helpers
│   ├── gradcam.py           # Grad-CAM heatmap generation & overlay blending
│   ├── evaluate.py          # Metrics, confusion matrix, ROC & training plots
│   ├── inference.py         # Shared predictor for CLI and web UI
│   └── train.py             # Two-stage training pipeline
├── tests/
│   └── test_pipeline.py     # Unit & integration tests
├── train.py                 # Training CLI entrypoint
├── evaluate.py              # Evaluation CLI entrypoint
├── predict.py               # Inference + Grad-CAM CLI
├── app.py                   # Local web demo server
└── requirements.txt
```

## Setup

Activate the local virtual environment (already created in `.venv` if set up):

- **Command Prompt (`cmd.exe`):**
  ```bat
  .\.venv\Scripts\activate.bat
  python app.py --port 8000
  ```
- **PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  python app.py --port 8000
  ```
- **Or run directly without activating:**
  ```bat
  .\.venv\Scripts\python.exe app.py --port 8000
  ```
Web demo: Open **http://127.0.0.1:8000** after starting app.py
Or create `.venv` from scratch:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

By default, `configs/default.yaml` points to `../bronchoscope/BI2K_3` (i.e., `c:\Users\HP\Downloads\bronchoscope\BI2K_3`).

```powershell
python train.py
```

Override options if desired (e.g., try `densenet121` or `resnet34`):

```powershell
python train.py --backbone densenet121 --finetune-epochs 15 --batch-size 32
```

Training artifacts are saved to `artifacts/`:
- `best_model.pt` — Best checkpoint by validation Macro F1
- `splits.csv` — Patient-disjoint train/val/test assignments
- `training_history.csv` & `training_curves.png`
- `test_metrics.json`, `test_predictions.csv`
- `confusion_matrix.png`, `roc_curves.png`, `sample_gradcam_grid.png`

### 2. Evaluate a Checkpoint

```powershell
python evaluate.py --split test
```

### 3. Predict on New Images (with Grad-CAM)

```powershell
python predict.py path\to\image.jpg --output-dir predictions
```

### 4. Launch Local Web UI

```powershell
python app.py --port 8000
```

Then open `http://127.0.0.1:8000` in your browser to upload a bronchoscopic image and inspect predicted probabilities and the Grad-CAM attention overlay.

### 5. Run Tests

```powershell
pytest -v
```
