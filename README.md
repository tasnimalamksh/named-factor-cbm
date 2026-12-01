# Named-Factor Concept Bottlenecks for Still-Image Action Recognition

Official code for the ICCIT 2026 paper:

> **Named-Factor Concept Bottlenecks for Still-Image Action Recognition: Compositional
> Generalization, Faithful Attribution, and the Limits of Typed Structure**<br>
> Md Tasnim Alam, Kushal Badal, Xiaohong Yuan, Kaushik Roy<br>
> *International Conference on Computer and Information Technology (ICCIT), 2026*

![Architecture](docs/figures/architecture.png)

## Overview

The method decomposes an action into **227 human-named factors**. Each factor group is read from
the input least able to leak the shortcut it must resist. A small trained head then classifies from
those named scores alone and never sees pixels.

| Group | # | Source | Example factors |
|---|---|---|---|
| Pose | 11 | symbolic predicates over a YOLO11x-pose COCO-17 skeleton (height-normalized) | `arms_raised`, `legs_astride`, `hand_near_face` |
| Relation | 13 | geometry between keypoints and the OWLv2 → SAM-2 object mask (identity-blind) | `hand_contact`, `astride_object`, `object_underfoot` |
| Object | 63 | CLIP ViT-L/14 on the object crop: 47 category + 16 affordance phrases | "a violin", "something a person can ride" |
| Scene | 140 | CLIP ViT-L/14 on a person-and-object-removed view | "a kitchen", "a horse stable" |

The **typed head** (about 26K parameters on Stanford-40) computes

```
ℓ = g_pose(a_p) + g_rel(a_r) + g_obj(a_o) + g_int(a_r ⊗ a_aff) + γ(x) · g_scene(a_s)
```

with MLP pose and relation branches, linear object and scene branches, a rank-8
relation × affordance interaction `g_int`, and a per-image scene gate γ. It is compared against
a capacity-matched **Flat-MLP** and a **Flat-Linear** read-out over the identical factors. All
perception models are frozen; only the head is trained.

The repository also contains the **relational-shift benchmark** (object swaps that break or
preserve the action's affordance, with an identity-swap artifact control and a non-CLIP degeneracy
filter), the compositional held-out verb–object evaluation, faithfulness and dimensionality
analyses, and the HICO-DET external test.

## Installation

```bash
git clone https://github.com/tasnimalamksh/named-factor-cbm.git
cd named-factor-cbm
conda create -n relcbm python=3.11 -y && conda activate relcbm
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .            # optional; scripts also work without it
make test                   # 51 unit tests: predicate math, compositor geometry, metrics, models
```

All perception models are frozen and download automatically on first use:
- **YOLO11x-pose** is saved to `weights/`.
- **OWLv2** (`google/owlv2-large-patch14-ensemble`), **SAM-2** (`facebook/sam2.1-hiera-large`)
  and **CLIP** (`openai/clip-vit-large-patch14`) come from the Hugging Face Hub.

Tested with Python 3.11, PyTorch 2.9.1 (CUDA 12.8) and transformers 4.57 on an NVIDIA RTX 4090.

## Data

| Dataset | Expected layout | Environment variable |
|---|---|---|
| [Stanford-40 Actions](http://vision.stanford.edu/Datasets/40actions.html) | `JPEGImages/ XMLAnnotations/ ImageSplits/` | `STANFORD40_ROOT` |
| [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) (trainval) | `JPEGImages/ Annotations/ ImageSets/Action/` | `VOC2012_ROOT` |
| [HICO-DET](https://websites.umich.edu/~ywchao/hico/) (optional, external test) | images + QPIC-format `trainval_hico.json` / `test_hico.json` | `HICO_ROOT` |

Splits:
- **Stanford-40:** the official training split is divided 3400 / 600 into train / val (stratified,
  seed 0). The official 5532-image test split is the test set.
- **VOC-2012 Action:** the official `train` split is divided into train / val with an
  image-disjoint early-stopping split, and the official `val` split is the test set. Persons
  labelled `other` and multi-label persons are excluded.

## Usage

### Quick check (about 30 min on one GPU)

Runs every stage on a small subset (12 train / 3 val / 6 test images per class) and writes to
`runs/smoke/`. This confirms the code works end-to-end. Accuracies on the subset are far below
full-data accuracy.

```bash
export STANFORD40_ROOT=/path/to/Stanford40
export VOC2012_ROOT=/path/to/VOCdevkit/VOC2012
bash scripts/run_pipeline.sh smoke        # or: make smoke
```

### Full pipeline

```bash
bash scripts/run_pipeline.sh full                                         # Stanford-40 + VOC-2012
HICO_ROOT=/path/to/hico_20160224_det bash scripts/run_pipeline.sh full    # + HICO-DET
```

Perception runs once and is cached under `features/<dataset>/`. Everything downstream reads the
cache, and each head trains in seconds on a CPU. Every stage can also be run on its own:

| Stage | Script | Output |
|---|---|---|
| index | `00_build_index.py --dataset D [--per-class TR VA TE]` | `features/D/index.parquet` |
| pose | `10_pose.py` | `pose.npz` (17×(x, y, conf), matched box, IoU, `pose_valid`) |
| objects | `20_objects.py` | `objects.npz` (agnostic + oracle-query boxes), SAM-2 masks |
| views + CLIP | `30_views_clip.py` | `clip.npz` (full, person, object, scene-only views; text banks) |
| factors | `40_factors.py` | `factors.npz` (227-D factors; two-branch baseline features) |
| heads | `50_train.py --variants all` | `results/D/train/<variant>.json`, checkpoints |
| probes | `51_probes.py` | crop-concat logistic regression, matched crop-PCA probe, CLIP zero-shot |
| benchmark | `60_assets.py`, `61_relshift_generate.py`, `62_relshift_eval.py` | relational-shift benchmark, `relshift.json` |
| composition | `70_compositional.py` | held-out verb–object GZSL (HM, AUC, top-5) |
| faithfulness | `71_faithfulness.py` | Spearman(contribution, deletion), top-3 vs random-3, Gini |
| dimensionality | `72_dimensionality.py` | effective rank, column correlation, centering retrains |
| errors | `73_error_analysis.py` | oracle-object / pose-failure / persistent errors; coverage |
| transfer | `74_cross_dataset.py` | VOC → Stanford-40 and Stanford-40 → VOC in the shared factor space |
| statistics | `75_stats.py` | McNemar (worst of 5 seeds), Holm, bootstrap CIs, TOST, FoM Δ |
| cost | `90_system_cost.py` | per-stage latency and GFLOPs |
| HICO-DET | `95_hico_det.py` | known-box mAP Full / Rare / Non-Rare, retention, object AUC |
| tables and figures | `80_make_tables.py`, `81_make_figures.py` | `paper/macros.tex`, `paper/tables/*.tex`, `paper/figures/*` |

Every stage accepts `--config`, `--limit`, `--seed`, `--device` and `--force`, and skips work
whose output already exists. No number is typed by hand: every table entry and LaTeX macro is
generated from `results/registry.json`, which records the value and the source JSON of each number.

See [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md) for hyperparameters, settings
and the known differences between numbers produced by this release and those reported in the paper.

## Repository layout

```
configs/            default.yaml, stanford40.yaml, voc2012.yaml
                    affordance_taxonomy.yaml      (16 affordance groups)
                    compositional_splits.yaml     (held-out verb–object pairs)
                    predicates.yaml               (sigmoid k, tau for every predicate)
                    concepts/object_bank.yaml     (47 categories + 16 affordances)
                    concepts/scene_bank.yaml      (140 scene concepts)
src/relcbm/
  data/             dataset parsers, cached-factor loader, checkpoints
  perception/       YOLO-pose matching, OWLv2 + SAM-2, CLIP encoder, inpainting views
  factors/          pose_predicates.py, relation_predicates.py, factor assembly
  models/           TypedCBM / FlatMLP / FlatLinear / TwoBranchCBM, variants, training
  benchmark/        compositor (removal, donor paste, feathering, donor rules)
  eval/             metrics (RRA_kappa, FoM, GZSL, effective rank, Gini), statistics
scripts/            numbered pipeline stages + run_pipeline.sh
tests/              unit tests with synthetic skeletons
docs/               implementation notes, architecture figure
```

## Key definitions

- **RRA_κ** is the chance-corrected relational-redirection accuracy on the *break* condition:
  `(mean credit − mean chance) / (1 − mean chance)`.
  - A break earns credit when the re-predicted class's canonical object lies in the donor's affordance group.
  - Chance is the fraction of classes whose canonical object lies in that group.
  - The score is 0 at chance level and negative when worse than chance.
- **Preserve-retention** is the fraction of *preserve* swaps whose re-predicted class keeps the
  original affordance group. **FoM** = HM(RRA_κ, preserve-retention).
- **Degeneracy filter:** a swap is degenerate if OWLv2 does not find the donor category in the
  pasted region. A CLIP-rank filter is computed as a second opinion; their agreement is reported
  as Cohen's κ.
- **Composition:** the held-out class logit is `ℓ_held(x) = ℓ_sibling(π(x))`, where π swaps the
  sibling's object-category factors for those of the held-out object. Evaluation uses
  calibrated-stacking GZSL, with the calibration constant chosen on the validation split.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{alam2026namedfactor,
  title     = {Named-Factor Concept Bottlenecks for Still-Image Action Recognition:
               Compositional Generalization, Faithful Attribution, and the Limits of Typed Structure},
  author    = {Alam, Md Tasnim and Badal, Kushal and Yuan, Xiaohong and Roy, Kaushik},
  booktitle = {Proceedings of the International Conference on Computer and Information Technology (ICCIT)},
  year      = {2026}
}
```

## License

This code is released under the MIT License (see [`LICENSE`](LICENSE)). Ultralytics YOLO is
AGPL-3.0. OWLv2, SAM-2, CLIP and all datasets are governed by their own licenses.
