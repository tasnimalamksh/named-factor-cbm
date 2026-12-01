# Implementation notes

This document lists the implementation details of the method, the settings used in this release,
and the known differences between numbers produced by this release and those reported in the paper.

## Method components

- **Factors (227):** 11 pose, 13 relation, 63 object (47 category + 16 affordance) and 140 scene
  factors, in this order. Names are listed in `src/relcbm/utils.py` (`Vocab`) and `configs/concepts/`.
- **Perception (frozen, cached):**
  - YOLO11x-pose (COCO-17), matched to the ground-truth person box (IoU ≥ 0.3).
  - OWLv2 large-ensemble for the interacting object, SAM-2.1-large for its mask.
  - CLIP ViT-L/14 for object and scene concepts.
- **Detection:** class-agnostic for all headline results. A class-conditioned "oracle query" pass
  is used only for ablations and the error decomposition.
- **Typed head:**
  - Four typed branches: MLP pose and relation, linear object and scene.
  - Per-branch LayerNorm, a rank-8 relation×affordance interaction and a per-image scene gate γ.
  - An auxiliary support-consistency head.
  - 25,875 trainable parameters on Stanford-40 (40 classes) and 13,635 on VOC-2012 (10 classes).
- **Flat baselines:** a capacity-matched Flat-MLP (hidden width chosen to match the typed head's
  parameter count: 25,768 on Stanford-40, 13,576 on VOC-2012) and a Flat-Linear read-out over the
  identical factors.
- **Training:** AdamW (lr 1e-3, weight decay 1e-4), batch 256, up to 200 epochs, early stopping on
  validation macro-mAP (patience 20, best checkpoint restored), 5 seeds (0–4).
  - Loss: cross-entropy, plus auxiliary per-branch cross-entropy (α = 1.0 / 1.0 / 0.5 / 0.25),
    branch-logit decorrelation (λ = 0.5), support loss (0.1) and L1 (β = 1e-4).
  - Concept-space scene augmentation: scene factors swapped within the batch (p = 0.5) or replaced
    by the training mean (p = 0.1).
- **Relational-shift benchmark:**
  - Conditions: break / preserve / identity (compositing-artifact control) / support.
  - Donors come from a training-only asset pool.
  - OWLv2 degeneracy filter, with a CLIP filter as a second opinion (agreement reported as Cohen's κ).
  - Metrics: RRA_κ, preserve-retention and FoM = HM(RRA_κ, preserve).
- **Composition:** one class held out per group in `configs/compositional_splits.yaml`, both orders.
  Calibrated-stacking GZSL, with the constant selected on validation. Reports HM, GZSL-AUC and top-5.
- **Statistics:** 5-seed mean ± SD, instance-bootstrap 95% CIs, exact McNemar (worst of five seeds),
  Holm correction over 3 model pairs × 2 datasets, and TOST at ±0.03.

## Settings in this release

| Item | Setting | File |
|---|---|---|
| Object category and affordance phrases | 47 + 16 phrases | `configs/concepts/object_bank.yaml` |
| Scene concepts | 140 place / context phrases | `configs/concepts/scene_bank.yaml` |
| Affordance taxonomy (category → group) | 16 groups | `configs/affordance_taxonomy.yaml` |
| Class → interacting objects (canonical first) | per dataset | `configs/stanford40.yaml`, `configs/voc2012.yaml` |
| Compositional groups | per dataset | `configs/compositional_splits.yaml` |
| Predicate sigmoid parameters (k, τ) | fixed defaults | `configs/predicates.yaml` |
| Branch widths | pose/relation hidden 96, gate hidden 26, support head 16 | `configs/default.yaml` |
| Contradictory-scene test | scene factors taken from a different-class test instance | `scripts/50_train.py` |
| Two-branch CBM baseline | linear(person-crop action + object phrases) + linear(full-image scene phrases) | `src/relcbm/models/heads.py` |
| Calibration (ECE) | temperature fitted on validation, 15-bin ECE on test | `scripts/80_make_tables.py` |

All phrase banks and the taxonomy are plain YAML and can be replaced without code changes.

## Differences from the numbers reported in the paper

The paper's experiments were run with an earlier implementation of this pipeline. Running this
release gives numbers in the same regime, but not identical digits. Known sources of difference:

1. **Concept phrase wording.** The object, affordance and scene phrase lists and the affordance
   taxonomy shipped here differ in wording from the lists used for the paper's experiments.
2. **VOC-2012 instance selection.** This release uses every single-label, non-`other` person
   (2188 / 393 / 2586 train / val / test). The paper's runs applied an additional instance filter
   (1934 / 346 / 2279). Stanford-40 splits are identical (3400 / 600 / 5532).
3. **HICO-DET source.**
   - This release uses the official `hico_20160224_det` images and the standard QPIC
     `trainval_hico.json` / `test_hico.json` annotations (600 HOI classes, standard 138-class rare split).
   - The paper's HICO-DET experiment used a subset of the dataset (69,404 train / 20,028 test
     instances) with a subset-derived rare split.
   - The HOI class is keyed on (verb id, object COCO id), because the QPIC test file has no
     `hoi_category_id`.
4. **Libraries and hardware.** Results depend on the transformers ports of OWLv2, SAM-2 and CLIP,
   YOLO11 weights, inpainting, donor sampling and seeds. SAM-2 latency in the transformers port is
   about 97 ms/image on an RTX 4090.
5. **Not included in this release:**
   - The verb-AUC of the geometric predicates on HICO-DET.
   - The HICO-DET compositional numbers.
   - The relabelled-target support-head accuracy.

## Known limitations

- **Support-head accuracy (`\SupBaccOld`).** When no object is detected, the relation predicates
  are all exactly zero, so the support head can read `obj_valid` from the relation factors even
  after the `no_object_detected` bit is removed. Its balanced accuracy is therefore trivially 1.0
  in this release. The support head is an auxiliary loss, so this does not affect the other results.
- **SAM-2 model-type warning.** The `facebook/sam2.1-hiera-large` checkpoint loads with a harmless
  "sam2_video → sam2" warning in transformers 4.57.

## Quick check on a small subset

`bash scripts/run_pipeline.sh smoke` runs every stage on 12 / 3 / 6 images per class for both
datasets and writes to `runs/smoke/`. Accuracies on this subset are far below full-data accuracy.
The run is meant to confirm that the code works end-to-end.
