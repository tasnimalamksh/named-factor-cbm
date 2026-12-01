"""Stage 80: results registry, LaTeX macros and tables.

Collects every reported number from results/**/*.json into results/registry.json (value +
source path), then writes paper/macros.tex (the macro names used in the paper) and
paper/tables/*.tex. A value that has not been produced by an actual run is written as
MISSING - no number is ever typed by hand.
"""
import _bootstrap  # noqa: F401

import math

import numpy as np

from relcbm.utils import load_json, resolve, save_json, out_root

R = out_root("results")
PAPER = out_root("paper")
(PAPER / "tables").mkdir(parents=True, exist_ok=True)
DS = {"S40": "stanford40", "VOC": "voc2012"}
reg = {}


def get(relpath, *keys):
    p = R / relpath
    if not p.exists():
        return None
    v = load_json(p)
    for k in keys:
        if isinstance(v, dict) and k in v:
            v = v[k]
        else:
            return None
    return v


def put(name, relpath, *keys):
    v = get(relpath, *keys)
    if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
        reg[name] = dict(value=float(v), source=f"results/{relpath}:" + ".".join(map(str, keys)))
    else:
        reg[name] = dict(value=None, source=f"results/{relpath}:" + ".".join(map(str, keys)))


def val(name):
    return reg.get(name, {}).get("value")


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "MISSING"
    return f"{x:.{nd}f}"


# ------------------------------------------------------------------ registry
for tag, ds in DS.items():
    for v in ["typed", "flat_mlp", "flat_linear", "prev_cbm", "typed_noint", "typed_nogate", "object_only",
              "typed_noaug", "typed_noaug_nogate", "typed_noscene", "typed_linear"]:
        for m in ["iid_acc", "contra_acc", "val_acc", "train_acc", "iid_map"]:
            for s in ["mean", "sd"]:
                put(f"{tag}.train.{v}.{m}.{s}", f"{ds}/train/{v}.json", m, s)
        put(f"{tag}.train.{v}.n_params", f"{ds}/train/{v}.json", "n_params")
        for m in ["rra_kappa", "break", "artifact", "break_corr", "preserve", "preserve_strict", "fom",
                  "support_flip_or_flag"]:
            for s in ["mean", "sd"]:
                put(f"{tag}.relshift.{v}.{m}.{s}", f"{ds}/relshift.json", "results", v, "nondeg", m, s)
            put(f"{tag}.relshift_unfiltered.{v}.{m}.mean", f"{ds}/relshift.json", "results", v, "unfiltered", m, "mean")
        for m in ["faith", "top3_over_rand3", "gini"]:
            put(f"{tag}.faith.{v}.{m}", f"{ds}/faithfulness.json", "results", v, m, "mean")
    for v in ["typed", "flat_mlp"]:
        for m in ["hm", "gzsl_auc", "top5_unseen", "naive_top1_unseen", "within_group_acc"]:
            put(f"{tag}.comp.{v}.{m}", f"{ds}/compositional.json", "summary", v, m, "mean")
    put(f"{tag}.comp.top5_floor", f"{ds}/compositional.json", "top5_floor")
    for g in ["pose", "rel", "obj", "scene", "all"]:
        put(f"{tag}.dim.{g}.eff_rank", f"{ds}/dimensionality.json", "groups", g, "eff_rank")
        put(f"{tag}.dim.{g}.nominal", f"{ds}/dimensionality.json", "groups", g, "nominal")
    put(f"{tag}.dim.obj_mean_corr", f"{ds}/dimensionality.json", "obj_mean_corr")
    for k in ["raw", "row_center", "softmax", "center_z"]:
        put(f"{tag}.center.{k}.obj_eff_rank", f"{ds}/dimensionality.json", "centering", k, "obj_eff_rank")
        put(f"{tag}.center.{k}.iid_acc", f"{ds}/dimensionality.json", "centering", k, "iid_acc")
    for k in ["crop_concat_logreg", "crop_pca_probe", "clip_zero_shot"]:
        put(f"{tag}.probe.{k}", f"{ds}/probes.json", k, "acc")
    for k in ["fixed_by_oracle_object", "pose_failure", "persists", "acc_with_object", "acc_without_object",
              "test_frac_without_object"]:
        put(f"{tag}.err.{k}", f"{ds}/error_analysis.json", "summary", k)
    put(f"{tag}.stats.fom_delta_int", "stats.json", ds, "fom_delta_interaction", "delta")
    put(f"{tag}.stats.iid_typed_vs_flat_mlp_p", "stats.json", ds, "iid_typed_vs_flat_mlp", "mcnemar_p_worst")
    for a, b in [("typed", "flat_mlp"), ("typed", "flat_linear"), ("flat_mlp", "flat_linear")]:
        put(f"{tag}.stats.{a}_vs_{b}.delta", "stats.json", ds, f"{a}_vs_{b}", "delta_rra")
        put(f"{tag}.stats.{a}_vs_{b}.holm_p", "stats.json", ds, f"{a}_vs_{b}", "holm_p")

    # calibration (temperature fitted on val, ECE on test) and support-head balanced accuracy
    ck = R / ds / "checkpoints"
    eces, baccs = [], []
    for f in sorted(ck.glob("typed_s*_test.npz")):
        z = np.load(f)
        if "logits_val" not in z:
            continue
        Ts = np.linspace(0.25, 5, 96)

        def nll(L, y, T):
            L = L / T
            L = L - L.max(1, keepdims=True)
            return float(-(L[np.arange(len(y)), y] - np.log(np.exp(L).sum(1))).mean())

        T = Ts[int(np.argmin([nll(z["logits_val"], z["y_val"], t) for t in Ts]))]
        P = np.exp((z["logits"] / T) - (z["logits"] / T).max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        conf, pred = P.max(1), P.argmax(1)
        bins = np.minimum((conf * 15).astype(int), 14)
        eces.append(sum(abs((pred[bins == b] == z["y"][bins == b]).mean() - conf[bins == b].mean()) * (bins == b).mean()
                        for b in range(15) if (bins == b).any()))
        if z["support"].size and "obj_valid" in z:
            sp, ov = z["support"].argmax(1) == 1, z["obj_valid"].astype(bool)
            if ov.any() and (~ov).any():
                baccs.append(0.5 * (sp[ov].mean() + (~sp[~ov]).mean()))
    reg[f"{tag}.ece_cal"] = dict(value=float(np.mean(eces)) if eces else None, source=f"results/{ds}/checkpoints/typed_s*_test.npz (T on val)")
    reg[f"{tag}.support_bacc"] = dict(value=float(np.mean(baccs)) if baccs else None, source=f"results/{ds}/checkpoints/typed_s*_test.npz")

# the QC file lives under features/, read it directly
for tag, ds in DS.items():
    p = out_root("features") / ds / "relshift_qc.json"
    reg[f"{tag}.qc.filter_kappa"] = dict(value=load_json(p).get("filter_kappa") if p.exists() else None,
                                         source=f"features/{ds}/relshift_qc.json:filter_kappa")
for k in ["voc_to_stanford", "stanford_to_voc"]:
    put(f"cross.{k}", "cross_dataset.json", "results", k, "acc")
for k in ["full", "rare", "nonrare", "retention", "poserel_full", "poserel_rare", "poserel_retention", "obj_auc",
          "verb_auc"]:
    put(f"hico.{k}", "hico_det.json", k)
for k in ["total_ms", "total_gflops", "owl_ms", "owl_gflops", "head_ms", "clip_ms", "yolo_ms", "sam_ms"]:
    put(f"cost.{k}", "system_cost.json", k)

info = {ds: (load_json(out_root("features") / ds / "index_info.json") if (out_root("features") / ds / "index_info.json").exists() else None)
        for ds in DS.values()}
save_json(dict(registry=reg, data_subsets=info), R / "registry.json")

# ------------------------------------------------------------------ macros (paper names)
MACROS = {
    "HicoBenchFull": ("hico.full", 3), "HicoBenchRare": ("hico.rare", 3), "HicoBenchNonRare": ("hico.nonrare", 3),
    "HicoBenchRetention": ("hico.retention", 3), "HicoBenchPoseRelFull": ("hico.poserel_full", 3),
    "HicoBenchPoseRelRare": ("hico.poserel_rare", 3), "HicoBenchPoseRelRetention": ("hico.poserel_retention", 3),
    "HicoObjAuc": ("hico.obj_auc", 2), "HicoVerbAuc": ("hico.verb_auc", 2),
    "HTwoHMval": ("S40.comp.typed.hm", 3), "HTwoHMvalVoc": ("VOC.comp.typed.hm", 3),
    "HTwoFlatHM": ("S40.comp.flat_mlp.hm", 3), "HTwoFlatHMVoc": ("VOC.comp.flat_mlp.hm", 3),
    "FaithFlatMlp": ("S40.faith.flat_mlp.faith", 2), "FaithFlatMlpVoc": ("VOC.faith.flat_mlp.faith", 2),
    "PrevCbmIid": ("S40.train.prev_cbm.iid_acc.mean", 2), "PrevCbmIidVoc": ("VOC.train.prev_cbm.iid_acc.mean", 2),
    "FilterKappa": ("S40.qc.filter_kappa", 2), "FilterKappaVoc": ("VOC.qc.filter_kappa", 2),
    "EceCalVoc": ("VOC.ece_cal", 3), "SupBaccOld": ("S40.support_bacc", 3),
    "EffObj": ("S40.dim.obj.eff_rank", 1), "EffScene": ("S40.dim.scene.eff_rank", 1),
    "EffPose": ("S40.dim.pose.eff_rank", 1), "EffRel": ("S40.dim.rel.eff_rank", 1),
    "FomFull": ("S40.relshift.typed.fom.mean", 2), "FomFullVoc": ("VOC.relshift.typed.fom.mean", 2),
    "FomObjOnly": ("S40.relshift.object_only.fom.mean", 2), "FomObjOnlyVoc": ("VOC.relshift.object_only.fom.mean", 2),
    "FomFlatMlp": ("S40.relshift.flat_mlp.fom.mean", 2), "FomFlatMlpVoc": ("VOC.relshift.flat_mlp.fom.mean", 2),
    "FomNoInt": ("S40.relshift.typed_noint.fom.mean", 2),
    "FaithTypedLin": ("S40.faith.typed_linear.faith", 2), "FaithFlatLin": ("S40.faith.flat_linear.faith", 2),
    "FaithTypedNoGate": ("S40.faith.typed_nogate.faith", 2),
    "CenterRawRank": ("S40.center.raw.obj_eff_rank", 1), "CenterZsRank": ("S40.center.center_z.obj_eff_rank", 1),
    "CenterRawIid": ("S40.center.raw.iid_acc", 3), "CenterZsIid": ("S40.center.center_z.iid_acc", 3),
    "DiagObjCorr": ("S40.dim.obj_mean_corr", 2), "DiagObjCorrVoc": ("VOC.dim.obj_mean_corr", 2),
    "CovVocValid": ("VOC.err.acc_with_object", 3), "CovVocInvalid": ("VOC.err.acc_without_object", 3),
    "CropPca": ("S40.probe.crop_pca_probe", 3), "CropPcaVoc": ("VOC.probe.crop_pca_probe", 3),
    "FomDeltaInt": ("S40.stats.fom_delta_int", 3), "FomDeltaIntVoc": ("VOC.stats.fom_delta_int", 3),
    "CostTotalMs": ("cost.total_ms", 0), "CostTotalGFLOPs": ("cost.total_gflops", 0),
    "CostOwlMs": ("cost.owl_ms", 0), "CostOwlGFLOPs": ("cost.owl_gflops", 0), "CostHeadMs": ("cost.head_ms", 2),
    "CostClipMs": ("cost.clip_ms", 0), "CostYoloMs": ("cost.yolo_ms", 0), "CostSamMs": ("cost.sam_ms", 0),
}
lines = ["% ---- macros.tex ----", "% auto-generated from results/registry.json -- do not edit"]
for mac, (key, nd) in MACROS.items():
    lines.append(f"\\newcommand{{\\{mac}}}{{{fmt(val(key), nd)}}}")
(PAPER / "macros.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ tables
def table(name, caption, label, header, rows, colspec):
    t = [f"% ---- {name}.tex ----", "% auto-generated from results/registry.json -- do not edit",
         "\\begin{table}[t]", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
         " & ".join(header) + " \\\\", "\\midrule"]
    t += [r if r.rstrip().endswith("\\\\") else r + " \\\\" for r in rows]
    t += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (PAPER / "tables" / f"{name}.tex").write_text("\n".join(t) + "\n")


pm = lambda k: (f"{fmt(val(k + '.mean'))}{{\\scriptsize$\\pm${fmt(val(k + '.sd'))}}}"
                if val(k + ".mean") is not None else "MISSING")
NAMES = {"S40": "Stanford-40", "VOC": "VOC-2012"}

table("T1_indistribution", "In-distribution accuracy (CBM columns mean$\\pm$seed SD; the crop-concat probe is a single deterministic fit).",
      "tab:iid", ["Dataset", "Typed", "Flat-MLP", "Flat-Linear", "Crop-concat logreg", "Crop-PCA (matched)"],
      [f"{NAMES[t]} & {pm(f'{t}.train.typed.iid_acc')} & {pm(f'{t}.train.flat_mlp.iid_acc')} & "
       f"{pm(f'{t}.train.flat_linear.iid_acc')} & {fmt(val(f'{t}.probe.crop_concat_logreg'))} & "
       f"{fmt(val(f'{t}.probe.crop_pca_probe'))}" for t in DS], "lccccc")

rows = []
for t in DS:
    rows.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{NAMES[t]}}}}} \\\\")
    for v, lab in [("typed", "Typed"), ("flat_mlp", "Flat-MLP"), ("flat_linear", "Flat-Linear"), ("prev_cbm", "Two-branch CBM")]:
        rows.append(f"\\quad {lab} & {pm(f'{t}.relshift.{v}.rra_kappa')} & {fmt(val(f'{t}.relshift.{v}.break.mean'))} & "
                    f"{fmt(val(f'{t}.relshift.{v}.artifact.mean'))}")
table("T2_relshift", "Relational-shift benchmark (OWLv2-non-degenerate; mean$\\pm$seed SD on RRA$_\\kappa$). "
      "\\emph{break}=class-flip rate; \\emph{artifact}=identity-swap flip (compositing-artifact control).",
      "tab:relshift", ["Model", "RRA$_\\kappa$", "break", "artifact"], rows, "lccc")

rows = []
for v, lab in [("typed", "Typed (aug+gate)"), ("typed_nogate", "$-$gate"), ("typed_noaug", "$-$aug"),
               ("typed_noaug_nogate", "$-$aug $-$gate"), ("typed_noscene", "scene-blind"), ("prev_cbm", "Two-branch CBM")]:
    rows.append(f"{lab} & " + " & ".join(f"{fmt(val(f'{t}.train.{v}.iid_acc.mean'))} & {fmt(val(f'{t}.train.{v}.contra_acc.mean'))}"
                                        for t in DS))
table("T3_scene", "Augmentation$\\times$gate grid: in-distribution and contradictory-scene accuracy (S40 / VOC).",
      "tab:scene", ["Variant", "IID S40", "contra S40", "IID VOC", "contra VOC"], rows, "lcccc")

table("T4_compsplit", "Compositional generalization to held-out verb--object pairs (calibration constant selected on validation, not test).",
      "tab:h2", ["Dataset", "HM (Typed)", "HM (Flat-MLP)", "GZSL-AUC", "top-5", "top-5 floor"],
      [f"{NAMES[t]} & {fmt(val(f'{t}.comp.typed.hm'))} & {fmt(val(f'{t}.comp.flat_mlp.hm'))} & "
       f"{fmt(val(f'{t}.comp.typed.gzsl_auc'))} & {fmt(val(f'{t}.comp.typed.top5_unseen'))} & {fmt(val(f'{t}.comp.top5_floor'))}"
       for t in DS], "lccccc")

rows = []
for v, lab in [("typed", "Typed"), ("object_only", "object-only"), ("typed_noint", "$-$interaction"),
               ("typed_nogate", "$-$gate"), ("flat_linear", "Flat-Linear"), ("flat_mlp", "Flat-MLP")]:
    rows.append(f"{lab} & {fmt(val(f'S40.train.{v}.iid_acc.mean'))} & {fmt(val(f'S40.relshift.{v}.rra_kappa.mean'))} & "
                f"{fmt(val(f'S40.relshift.{v}.preserve.mean'))} & {fmt(val(f'S40.relshift.{v}.fom.mean'))} & "
                f"{fmt(val(f'VOC.relshift.{v}.fom.mean'))}")
table("T5_ablation", "Ablations on the figure of merit FoM$=$HM(RRA$_\\kappa$, preserve-retention). IID and RRA$_\\kappa$ are Stanford-40.",
      "tab:ablation", ["Variant", "in-dist.", "RRA$_\\kappa$", "pres.", "FoM$_{\\text{S40}}$", "FoM$_{\\text{VOC}}$"], rows, "lccccc")

table("T6_faithfulness", "Interpretability: faith=Spearman(contribution, deletion) for Typed; obj-er/scene-er = participation-ratio effective rank.",
      "tab:interp", ["Dataset", "faith", "obj-er", "scene-er"],
      [f"{NAMES[t]} & {fmt(val(f'{t}.faith.typed.faith'))} & {fmt(val(f'{t}.dim.obj.eff_rank'), 1)} & "
       f"{fmt(val(f'{t}.dim.scene.eff_rank'), 1)}" for t in DS], "lccc")

rows = []
for k, lab in [("raw", "raw"), ("row_center", "row-center"), ("softmax", "softmax"), ("center_z", "center$+$z-score")]:
    rows.append(f"{lab} & {fmt(val(f'S40.center.{k}.obj_eff_rank'), 1)} & {fmt(val(f'S40.center.{k}.iid_acc'))} & "
                f"{fmt(val(f'VOC.center.{k}.obj_eff_rank'), 1)} & {fmt(val(f'VOC.center.{k}.iid_acc'))}")
table("T8_center", "Phrase-bank centering (post-hoc; object-bank effective rank and IID).", "tab:center",
      ["Transform", "rank$_{\\text{obj}}$ S40", "IID S40", "rank$_{\\text{obj}}$ VOC", "IID VOC"], rows, "lcccc")

missing = sorted(k for k, v in reg.items() if v["value"] is None)
lines = ["# PAPER_NUMBERS (auto-generated)", "", "Every number with the JSON it comes from. `MISSING` = not produced by a run.", "",
         "| key | value | source |", "|---|---|---|"]
lines += [f"| {k} | {fmt(v['value'], 4)} | `{v['source']}` |" for k, v in sorted(reg.items())]
(PAPER / "PAPER_NUMBERS.md").write_text("\n".join(lines) + "\n")
print(f"registry: {len(reg)} keys, {len(reg) - len(missing)} filled, {len(missing)} MISSING")
print("wrote paper/macros.tex, paper/tables/*.tex, paper/PAPER_NUMBERS.md")
