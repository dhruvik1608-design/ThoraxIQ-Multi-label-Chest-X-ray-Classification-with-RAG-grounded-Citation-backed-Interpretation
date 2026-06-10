# ThoraxIQ — NIH ChestX-ray14 Multi-label Classification + RAG-grounded LLM Interpretation

A multi-label chest X-ray classifier (ResNet-18, VGG-19, and a custom CNN) over the
14 ChestX-ray14 findings, plus a Retrieval-Augmented Generation (RAG) layer that turns
the model's predictions into a **structured, citation-backed, uncertainty-aware**
interpretation with an explicit **non-diagnostic disclaimer**.

> ⚠️ **Non-diagnostic.** This is an assistive research/triage tool. It does **not** provide a
> medical diagnosis and must always be reviewed by a qualified radiologist or physician.

---

## What's inside

| Stage | What it does | Code |
|---|---|---|
| Data | Kaggle download, **patient-wise** leakage-safe splits, dataset + transforms | [src/data/](src/data/) |
| Models | ResNet-18 & VGG-19 (transfer learning) + a custom CNN | [src/models/](src/models/) |
| Training | class-weighted BCE / focal loss, AMP, MLflow tracking, best-checkpoint saving | [src/train.py](src/train.py) |
| Evaluation | per-label AUROC / PR-AUC, micro/macro F1, ROC & PR curves, learning curves, failure analysis | [src/evaluate.py](src/evaluate.py), [src/metrics.py](src/metrics.py) |
| Explainability | Grad-CAM heatmaps per predicted finding | [src/gradcam.py](src/gradcam.py) |
| RAG | curated knowledge base → chunk/embed → local vector search | [src/rag/](src/rag/) |
| LLM layer | grounded, cited summary with disclaimer (Claude, with offline fallback) | [src/rag/interpret.py](src/rag/interpret.py) |
| API | FastAPI `/predict` and `/interpret` demo | [api/main.py](api/main.py) |

---

## Repository layout

```
configs/default.yaml      # all settings; override on the CLI with -o key=value
src/                      # library code (data, models, training, eval, gradcam, rag)
src/rag/knowledge_base/   # curated, citable notes (14 findings + caveats + disclaimer)
scripts/01..07            # runnable pipeline steps
api/main.py               # FastAPI demo
checkpoints/  reports/  mlruns/  data/   # created as you run
```

---

## Install

The project targets **Python 3.11–3.14** on Windows/Linux. For **GPU (CUDA)** support, install
torch from the CUDA index *first*, then the rest:

```powershell
# 1) (recommended) a virtual env
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) GPU build of torch (CUDA 12.x). Skip the --index-url line for CPU-only.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3) everything else
pip install -r requirements.txt
```

Verify the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 1. Get the data

You need a free **Kaggle API token**:

1. Create a Kaggle account, then **Profile → Settings → API → Create New Token** (downloads `kaggle.json`).
2. Put it at `%USERPROFILE%\.kaggle\kaggle.json` (Windows), or set `KAGGLE_USERNAME` / `KAGGLE_KEY`.

Then download (the full set is ~45 GB — store it on a drive with room, e.g. `C:\data`):

```powershell
python scripts/01_download_data.py --dest C:/data/nih-chestxray14
```

Point the config at where the images and `Data_Entry_2017.csv` live (edit
[configs/default.yaml](configs/default.yaml) → `paths.image_root` / `paths.metadata_csv`, or pass
`-o paths.image_root=...`). The loader resizes every image to 224×224, so the full-resolution or a
pre-resized download both work.

## 2. Make leakage-safe splits

```powershell
python scripts/02_make_splits.py
```

Splits are **patient-wise** (no patient appears in more than one split) and the script asserts there
is no patient overlap. Outputs go to `data/splits/{train,val,test}.csv`.

## 3. Train (all three models)

```powershell
python scripts/03_train.py -o model.name=resnet18
python scripts/03_train.py -o model.name=vgg19   -o data.batch_size=16   # VGG-19 is memory-hungry
python scripts/03_train.py -o model.name=custom_cnn -o model.pretrained=false
```

- Selection metric is **validation mean AUROC**; the best checkpoint is saved to
  `checkpoints/<model>_best.pt` (with per-label thresholds tuned on validation).
- Imbalance handling: `-o loss.type=focal` or keep the default class-weighted BCE.
- Track runs: `mlflow ui --backend-store-uri ./mlruns` then open http://localhost:5000.

> 8 GB GPU tips: keep `data.batch_size` at 16–32, leave `train.amp=true` (mixed precision). For
> VGG-19, start at batch size 16.

## 4. Evaluate

```powershell
python scripts/04_evaluate.py -o model.name=resnet18
```

Writes to `reports/`: a per-label AUROC/PR-AUC table, summary JSON, test predictions, ROC/PR/AUROC
figures, learning curves, and a confident-mistakes failure list.

## 5. Grad-CAM

```powershell
python scripts/05_gradcam.py --image C:/data/nih-chestxray14/images_001/images/00000001_000.png
# or pick findings explicitly:
python scripts/05_gradcam.py --image x.png --classes Cardiomegaly,Effusion
```

Saves an overlay panel to `reports/figures/gradcam/`.

## 6. Build the RAG index

```powershell
python scripts/06_build_rag.py
```

Chunks [src/rag/knowledge_base/](src/rag/knowledge_base/), embeds with a local
`sentence-transformers` model, and saves a NumPy vector index to `data/rag_index/`. No external
vector DB or API key needed.

## 7. Grounded interpretation

```powershell
# Optional — for the full LLM summary (Claude Opus 4.8). Without it, an offline templated
# summary is produced (still grounded + cited).
$env:ANTHROPIC_API_KEY = "sk-ant-..."

python scripts/07_interpret.py --image C:/data/nih-chestxray14/images_001/images/00000001_000.png
```

The LLM is constrained to **only** use retrieved snippets, must **cite** them by id (e.g.
`[cardiomegaly#1]`), uses uncertainty-aware phrasing tied to each probability/threshold, and always
includes the non-diagnostic disclaimer. The output schema is enforced via structured outputs.

---

## API demo

```powershell
uvicorn api.main:app --reload
```

- `GET  /health` — model + index status.
- `POST /predict` — multipart image upload → 14 probabilities + thresholded flags.
- `POST /interpret` — `/predict` plus the grounded, cited interpretation.

```powershell
curl.exe -F "file=@C:/data/nih-chestxray14/images_001/images/00000001_000.png" http://127.0.0.1:8000/predict
```

Set `CHESTXRAY_CHECKPOINT` to use a specific checkpoint; otherwise it loads
`checkpoints/<model.name>_best.pt`.

---

## Configuration

Everything lives in [configs/default.yaml](configs/default.yaml). Override any value on the command
line, e.g. `-o train.epochs=10 -o loss.type=focal -o data.batch_size=16`. Key groups: `paths`,
`data`, `model`, `loss`, `train`, `eval`, `tracking`, `rag`, `llm`. Random seeds are fixed for
reproducibility.

## The 14 findings

`Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax,
Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia`. Targets are 14-dim multi-hot
vectors; the model outputs 14 independent sigmoid probabilities. `No Finding` = all zeros.

## Deliverables map

- **Source code:** training/eval/inference (incl. Grad-CAM) and RAG build/query — this repo.
- **Checkpoints:** `checkpoints/<model>_best.pt` (ResNet-18, VGG-19, custom CNN).
- **Report artifacts:** `reports/` (per-label AUROC/PR-AUC table, F1, curves, failure analysis,
  Grad-CAM figures) + example grounded LLM summaries from script 07.
- **Optional:** FastAPI demo (`api/main.py`) and MLflow tracking logs (`mlruns/`).

---

### Responsible-use note

Model predictions reflect patterns learned from **noisy, text-mined labels** and are **not**
confirmed findings. Performance degrades on rare findings, subtle lesions, and portable/AP or
poorly-inspired films. Always keep a qualified clinician in the loop.
