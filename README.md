# Urban Morphology Classification with Deep Learning

**Course:** CSC 4850/6850 - Machine Learning, Spring 2026
**Final Project - Source Code Submission**

This package classifies satellite tiles of cities into one of three urban
morphology classes - **grid**, **radial**, or **organic** - using three deep
neural-network architectures and compares their generalisation behaviour.

| Model       | Type               | Trainable parameters                        |
|-------------|--------------------|---------------------------------------------|
| ResNet-18   | CNN (residual)     | layer4 + fc                                 |
| ResNet-50   | CNN (residual)     | layer3 + layer4 + fc (with Dropout 0.4)     |
| ViT-B/16    | Vision Transformer | last encoder block + custom classifier head |

All three models are transfer-learned from ImageNet weights, fine-tuned
under a class-imbalance-weighted cross-entropy loss, and swept across
learning-rate / batch-size grids and dataset-size fractions.

---

## 1. Repository layout

```
urban_morphology_ml/
|-- README.md                  <- you are here
|-- requirements.txt           <- Python dependencies
|-- .gitignore
|
|-- data/
|   `-- raw/                   <- original Sentinel-2 / OSM .tif rasters per city
|
|-- dataset/                   <- labelled 224x224 PNG tiles
|   |-- train/{grid,radial,organic}/
|   |-- val/{grid,radial,organic}/
|   |-- test_seen/{grid,radial,organic}/    <- tiles from cities the model TRAINED on
|   `-- test_unseen/{grid,radial,organic}/  <- tiles from cities held out of training
|
|-- scripts/                   <- data-prep utilities (CLI)
|   |-- tile_generator.py      <- cut every .tif in data/raw/ into 224x224 PNG tiles
|   |-- tile_single.py         <- tile a single city
|   |-- organize_tiles.py      <- interactive labeller / sorter
|   |-- review_tiles.py        <- review an existing labelled folder
|   |-- review_with_classification.py  <- review + run a saved model on each tile
|   |-- split_dataset.py       <- (legacy) random tile-level 70/15/15 split
|   |-- split_by_city.py       <- (current) city-level holdout split - use this
|   `-- interpretability.py    <- reusable Grad-CAM / ViT-attention module (imported by interpretability.ipynb)
|
`-- models/                    <- training + evaluation notebooks + checkpoints
    |-- model_training.ipynb            <- ResNet-18 training, HP sweep, dataset-size sweep
    |-- model_training_resnet50.ipynb   <- ResNet-50 deeper backbone with dropout head
    |-- model_training_vit.ipynb        <- ViT-B/16 vision transformer
    |-- evaluation.ipynb                <- compare 3 models on the random-split test set
    |-- evaluation_unseen.ipynb         <- compare 3 models on HELD-OUT cities (the honest one)
    |-- interpretability.ipynb          <- Grad-CAM + ViT attention maps (what the model looks at)
    |-- best_resnet18.pth               <- saved best-epoch weights
    |-- best_resnet50.pth
    `-- best_vit.pth
```

---

## 2. Install

Python **3.10 or newer** is recommended.

From the project root:

```bash
# 1. Create a virtual environment (one time)
python -m venv .venv

# 2. Activate it
source .venv/bin/activate              # macOS / Linux
.venv\Scripts\activate                 # Windows (PowerShell or cmd)

# 3. Install all dependencies
pip install -r requirements.txt
```

If `pip install -r requirements.txt` fails on `torch` or `torchvision`
(very common - these wheels are platform-specific), install them first
using the official selector at <https://pytorch.org/get-started/locally/>,
then re-run `pip install -r requirements.txt` for the remaining packages.

---

## 3. How to run all the experiments

The labelled tile dataset and the trained checkpoints are already
included, so you can jump straight to evaluation. The full
pipeline is documented end-to-end below in case you want to reproduce
from raw rasters.

### 3.1 Quick path: just reproduce the reported results

```bash
jupyter notebook models/evaluation_unseen.ipynb
```

Run all cells. The notebook loads `best_resnet18.pth`, `best_resnet50.pth`
and `best_vit.pth`, evaluates each on `dataset/test_unseen/`, and prints:

* accuracy, macro precision / recall / F1 per model
* per-class confusion matrices (counts and recall-normalised)
* per-city accuracy on each held-out city
* a same-city vs. held-out-city comparison bar chart

`models/evaluation.ipynb` reproduces the (inflated) random-split numbers
for reference - see *Why two evaluation notebooks?* below.

### 3.2 Re-train all three models from scratch

Open the three training notebooks and run all cells in order:

```bash
jupyter notebook models/model_training.ipynb              # ResNet-18
jupyter notebook models/model_training_resnet50.ipynb     # ResNet-50
jupyter notebook models/model_training_vit.ipynb          # ViT-B/16
```

Each notebook performs:

1. transfer learning from ImageNet pretrained weights (backbone partially frozen)
2. class-imbalance weighting in the cross-entropy loss
3. a hyperparameter sweep over (learning rate x batch size)
4. a dataset-size sweep at 25 / 50 / 75 / 100 % of the training tiles
5. saves the best-epoch checkpoint to `models/best_<arch>.pth`

After re-training, run `models/evaluation_unseen.ipynb` to evaluate.

### 3.3 Full pipeline from raw .tif rasters

If you want to rebuild the dataset from scratch:

```bash
# 1. Cut every .tif in data/raw/ into 224x224 PNG tiles
python scripts/tile_generator.py
#    (or: python scripts/tile_single.py <city>)

# 2. Label / sort tiles into morphology classes (interactive)
python scripts/organize_tiles.py

# 3. Build the city-level holdout split
python scripts/split_by_city.py
```

`split_by_city.py`:
* sweeps every existing tile under `dataset/{train,val,test_seen,test_unseen}/`
* moves all tiles for the held-out cities into `dataset/test_unseen/`
* tile-randomly splits the remaining cities 70 / 15 / 15 into
  `train/`, `val/`, `test_seen/`
* prints a sanity check confirming **train and test_unseen share no cities**

Default held-out cities (override with `--hold class:city ...`):

| class   | held out             |
|---------|----------------------|
| grid    | melbourne, phoenix   |
| organic | tokyo, rio           |
| radial  | paris, tehran        |

---

## 4. Hyperparameter sweep grid

Each training notebook sweeps:

* learning rate in {1e-3, 1e-4} for ResNets, {1e-4, 1e-5} for ViT
* batch size   in {16, 32}      for ResNets, {8, 16}     for ViT

Extend either list inside the notebook to widen the search.

| Model       | Optimiser                     | Scheduler             |
|-------------|-------------------------------|-----------------------|
| ResNet-18   | Adam,  weight_decay = 1e-4    | StepLR(step=5, g=0.5) |
| ResNet-50   | Adam,  weight_decay = 1e-4    | CosineAnnealingLR     |
| ViT-B/16    | AdamW, weight_decay = 1e-2    | CosineAnnealingLR     |

---

## 5. Why two evaluation notebooks?

`split_dataset.py` shuffles tiles within each class, so every city ends
up in *both* train and test - the model learns city-specific texture
and colour and reports ~99 % test accuracy that does not reflect how it
would behave on a city it has never seen.

`split_by_city.py` + `evaluation_unseen.ipynb` is the **city-level
holdout protocol** - the test set contains *only* cities the model has
never trained on. This is the honest measurement of generalisation,
and it is the protocol used in our final report.

`evaluation.ipynb` (legacy, random-split) is kept in the package so the
teacher can confirm the inflated number for themselves and see the gap.

---

## 6. Data sources

* **Street networks -> labels** - OpenStreetMap (downloaded via Overpass API)
* **Imagery -> tiles** - Sentinel-2 cloud-free RGB composites

The raw GeoTIFFs are included under `data/raw/` (one per city). The
already-tiled and already-labelled PNGs are under `dataset/`.

---

## 7. Third-party libraries used (cited as required by the project description)

The implementation uses the following open-source libraries; per the
course rules, code provided by these libraries is **not counted as our
workload**:

* `torch`, `torchvision` - PyTorch (Paszke et al., NeurIPS 2019).
  Pretrained ResNet-18, ResNet-50, and ViT-B/16 backbones.
* `scikit-learn` - confusion matrix, classification report, accuracy.
* `numpy`, `matplotlib`, `seaborn` - numerical computing and plotting.
* `Pillow`, `rasterio` - image and GeoTIFF I/O.
* `jupyter`, `ipykernel` - notebook environment.

The full pinned list is in `requirements.txt`.

Reference architectures:

* He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016
  (ResNet-18, ResNet-50).
* Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for
  Image Recognition at Scale*, ICLR 2021 (ViT-B/16).

---

## 8. Mechanistic interpretability — what is each model looking at?

Empirical accuracy tells us *how often* the models are right but not
*why*. `models/interpretability.ipynb` adds two saliency techniques on
top of the trained checkpoints so we can inspect the decision:

| Model      | Technique                  | Hooked into                         |
|------------|----------------------------|-------------------------------------|
| ResNet-18  | **Grad-CAM**               | `model.layer4` (last conv block)    |
| ResNet-50  | **Grad-CAM**               | `model.layer4` (last conv block)    |
| ViT-B/16   | **Last-layer [CLS] attention** | `encoder.layers[-1].self_attention` |
| ViT-B/16   | **Attention rollout**      | every encoder layer (Abnar & Zuidema 2020) |

```bash
jupyter notebook models/interpretability.ipynb
```

The notebook samples one tile per held-out city per class from
`dataset/test_unseen/`, runs all four saliency methods, overlays the
heatmaps on the original tiles, annotates each panel with the model's
prediction (OK / X vs the true label), and writes the figures to
`models/figures/interpretability/`. It also reports a quantitative
"area-fraction needed to capture 50 % / 80 % of saliency mass" summary
per (model, technique) — lower is more spatially focused.

The plumbing is in `scripts/interpretability.py` and is import-friendly:

```python
from interpretability import GradCAM, ViTAttention, explain_image
with GradCAM(resnet50, target_layer=resnet50.layer4) as cam:
    heatmap, pred = cam(input_tensor)        # 224x224 numpy array in [0,1]
with ViTAttention(vit) as va:
    va.forward(input_tensor)
    rollout_map  = va.rollout()              # 14x14, normalised
    last_cls_map = va.last_layer_cls()
```

This upgrades the project from "good empirical study" to a
**mechanistic** account: when the ViT generalises to held-out cities
its rollout map sharpens onto road geometry (the morphological signal),
whereas the ResNets' Grad-CAMs on the same tiles spread across uniform
vegetation, roofs and water — exactly the city-specific shortcut that
the seen→unseen accuracy gap implies.

References:
* Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
* Abnar & Zuidema, *Quantifying Attention Flow in Transformers*, ACL 2020.

---

## 9. Workload distribution

* **Tobenna Igbokwe** - data gathering, model training
* **Jahvarie Innerarity** - preprocessing, predictions and performance comparison
* **Edu M. Okpok** - data testing, methodology documentation
* **All members** - final report and presentation
