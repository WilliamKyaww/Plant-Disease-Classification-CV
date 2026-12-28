"""
Every protocol-v2 result in one self-contained HTML page, for the owner's notes.

    python -m src.results_html --out "<folder>/All Results.html"

The page reads saved artefacts only: scores, rung comparisons, family
statistics, coarse tasks, robustness, stress test, learning-rate check and
smoke records under ``results/v2``. Where they exist locally, it also reads
the run records and per-image outputs under ``results/v2/*/runs`` (ignored by
Git), for training details, all-15-class PlantVillage scores and the
paper-style Field-PV accuracy. Nothing is recomputed from images and no
model is run. Seed rows open with a click on any summary row.

EfficientNet-B0 runs exist in C0 and the learning-rate check but are left
out (DEC-004 amendment).
"""
from __future__ import annotations

import argparse
import csv
import glob
import html
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

try:
    from src.utils import CLASS_NAMES, CROP_CLASSES, FOLDER_METADATA, PROJECT_ROOT
except ImportError:  # pragma: no cover - package-relative fallback
    from .utils import CLASS_NAMES, CROP_CLASSES, FOLDER_METADATA, PROJECT_ROOT

RESULTS = os.path.join(PROJECT_ROOT, "results", "v2")
MODELS = ("resnet50", "convnext_tiny", "vit_small", "swin_tiny")
NAMES = {"resnet50": "ResNet50", "convnext_tiny": "ConvNeXt-Tiny", "vit_small": "ViT-Small/16",
         "swin_tiny": "Swin-Tiny"}
FAMILY = {"resnet50": "CNN", "convnext_tiny": "CNN", "vit_small": "Transformer", "swin_tiny": "Transformer"}
SEEDS = (41, 42, 43)
COND_ORDER = ("C0", "C1", "A-BR", "A-LR", "C2", "C3")
LADDER = ("C0", "C1", "C2", "C3")
ABLATION = ("C1", "A-BR", "A-LR", "C2")
COND_DESC = {
    "C0": "Plain fine-tuning: resize and flips only",
    "C1": "C0 + colour and geometric augmentation (the paper's basic augmentation)",
    "A-BR": "C1 + background replacement only (ablation)",
    "A-LR": "C1 + leaf resizing only (ablation)",
    "C2": "C1 + background replacement + leaf resizing",
    "C3": "C2 + auxiliary species head + channel orthogonal constraint (DEC-016)",
}
COND_DIRS = {"C0": "c0", "C1": "c1", "C2": "c2", "C3": "c3",
             "A-BR": "ablation/four_models/A-BR", "A-LR": "ablation/four_models/A-LR"}
RUN_ROOTS = {"C0": "c0/runs", "C1": "c1/runs", "C2": "c2/runs", "C3": "c3/runs",
             "A-BR": "ablation/runs", "A-LR": "ablation/runs"}
EXTERNAL = (("plantdoc", "PlantDoc"), ("field_pv", "Field-PV"))
COMPARISONS = (  # (title, file, higher rung, lower rung)
    ("C1 against C0: ordinary augmentation", "c1/compare_C1_vs_C0.json", "C1", "C0"),
    ("C2 against C1: leaf-aware augmentation", "c2/compare_C2_vs_C1.json", "C2", "C1"),
    ("C3 against C2: species head and orthogonal constraint", "c3/compare_C3_vs_C2.json", "C3", "C2"),
    ("C2 against C0", "c2/compare_C2_vs_C0.json", "C2", "C0"),
    ("C3 against C0", "c3/compare_C3_vs_C0.json", "C3", "C0"),
    ("A-BR against C1: background replacement alone", "ablation/four_models/compare_A-BR_vs_C1.json", "A-BR", "C1"),
    ("A-LR against C1: leaf resizing alone", "ablation/four_models/compare_A-LR_vs_C1.json", "A-LR", "C1"),
    ("C2 against A-BR: adding leaf resizing", "ablation/four_models/compare_C2_vs_A-BR.json", "C2", "A-BR"),
    ("C2 against A-LR: adding background replacement", "ablation/four_models/compare_C2_vs_A-LR.json", "C2", "A-LR"),
    ("A-LR against A-BR: which half matters more", "ablation/four_models/compare_A-LR_vs_A-BR.json", "A-LR", "A-BR"),
)
STATISTICS = {"C0": "c0/statistics.json", "C1": "c1/statistics.json", "C2": "c2/statistics.json",
              "C3": "c3/statistics.json"}
ROBUSTNESS = {"C0": "robustness/c0/robustness_C0.json", "C1": "robustness/c1/robustness_C1.json",
              "A-BR": "robustness/ablation/four_models/robustness_A-BR.json",
              "A-LR": "robustness/ablation/four_models/robustness_A-LR.json",
              "C2": "robustness/c2/robustness_C2.json", "C3": "robustness/c3/robustness_C3.json"}
CORRUPTION_GROUPS = {
    "lighting": ("darker", "brighter", "low_contrast", "colour_cast", "shadow"),
    "camera": ("defocus_blur", "motion_blur", "sensor_noise", "jpeg", "low_resolution"),
    "framing": ("zoom_out", "cut_off"),
}
HEALTHY = sorted(m["class_label"] for m in FOLDER_METADATA.values() if m["disease"] == "healthy")
CROP_OF = np.zeros(15, dtype=int)
for _meta in FOLDER_METADATA.values():
    CROP_OF[_meta["class_label"]] = CROP_CLASSES[_meta["crop"]]
# Gui et al. (2021): Table 2 headline (38 classes, 665 images) and the counts for our 15 classes
# derived from their Table 3 (docs/research/papers/gui2021-fpdr.md). One run, accuracy.
PAPER = {"headline_baseline": 0.4181, "headline_full": 0.7203, "ours_baseline": 64 / 227, "ours_full": 158 / 227}


# --------------------------------------------------------------------------- loading

def _path(rel: str) -> str:
    return os.path.join(RESULTS, *rel.split("/"))


def _json(rel: str):
    p = _path(rel)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as handle:
        return json.load(handle)


def _mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


class Data:
    """Everything the page shows, gathered once."""

    def __init__(self, results: str = RESULTS):
        global RESULTS
        RESULTS = results
        self.scores, self.summary, self.variants = {}, {}, {}
        self.sources = []
        for cond, rel in COND_DIRS.items():
            data = _json(f"{rel}/scores.json")
            if data is None:
                continue
            self.sources.append(f"{rel}/scores.json")
            for row in data["per_run"]:
                if row["model"] not in MODELS:
                    continue
                self.variants[(cond, row["variant"], row["space"], row["dataset"], row["model"], row["seed"])] = row
                if row["variant"] == "dec014" and row["space"] == "full":
                    self.scores[(cond, row["model"], row["seed"], row["dataset"])] = row
            for entry in data["summary"]:
                if entry["model"] in MODELS:
                    self.summary[(cond, entry["variant"], entry["space"], entry["dataset"], entry["model"])] = entry
        self.conditions = [c for c in COND_ORDER if any(k[0] == c for k in self.scores)]
        self.records = {}
        for cond in self.conditions:
            for p in glob.glob(os.path.join(_path(RUN_ROOTS[cond]), "*", "run_record.json")):
                with open(p, encoding="utf-8") as handle:
                    rec = json.load(handle)
                cfg = rec.get("config", {})
                if rec.get("kind") == "experiment" and cfg.get("condition") == cond and cfg.get("model") in MODELS:
                    rec["_folder"] = os.path.dirname(p)
                    self.records[(cond, cfg["model"], cfg["seed"])] = rec
        self.compare = [(t, _json(f), a, b, f) for t, f, a, b in COMPARISONS if _json(f) is not None]
        self.statistics = {c: _json(f) for c, f in STATISTICS.items() if _json(f) is not None}
        self.coarse = {c: _json(f"{COND_DIRS[c]}/coarse_tasks.json") for c in self.conditions}
        self.robustness = {c: _json(f) for c, f in ROBUSTNESS.items() if _json(f) is not None}
        self.stress = {}
        # The first stress run (results/v2/stress/) comes first; later runs sit in subfolders, so a
        # condition repeated as a reproduction check is shown from its original run.
        for p in sorted(glob.glob(os.path.join(RESULTS, "stress", "**", "stress_backgrounds.json"), recursive=True),
                        key=lambda q: (q.count(os.sep), q)):
            with open(p, encoding="utf-8") as handle:
                data = json.load(handle)
            rel = os.path.relpath(p, RESULTS).replace("\\", "/")
            for cond in data["summary"]:
                self.stress.setdefault(cond, []).append((rel, data))
        self.lrcheck = []
        if os.path.isfile(_path("lrcheck/summary.csv")):
            with open(_path("lrcheck/summary.csv"), encoding="utf-8") as handle:
                self.lrcheck = [r for r in csv.DictReader(handle) if r["model"] in MODELS]
        self.lrchoice = (_json("lrcheck/choice.json") or {}).get("choice", {})
        self.smoke = []
        for p in sorted(glob.glob(os.path.join(RESULTS, "smoke", "*", "run_record_*.json"))):
            with open(p, encoding="utf-8") as handle:
                rec = json.load(handle)
            rec["_file"] = os.path.relpath(p, RESULTS).replace("\\", "/")
            self.smoke.append(rec)
        self.checks = []

    # --- per-seed values
    def ext(self, cond, model, seed, ds, key):
        row = self.scores.get((cond, model, seed, ds))
        return row[key] if row else None

    def pv(self, cond, model, seed, split, key):
        rec = self.records.get((cond, model, seed))
        try:
            return rec["evaluation"][split][key]
        except (TypeError, KeyError):
            return None

    def seeds(self, cond, model):
        return [s for s in SEEDS if (cond, model, s, "plantdoc") in self.scores]


# --------------------------------------------------------------------------- formatting

def f3(x, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def pm(values, digits: int = 3) -> str:
    m, s = _mean_sd(values)
    return "–" if m is None else f"{m:.{digits}f} <span class='sd'>± {s:.{digits}f}</span>"


def ci(pair) -> str:
    return "" if not pair else f"<span class='ci'>[{pair[0]:.3f}, {pair[1]:.3f}]</span>"


def signed(x) -> str:
    return "–" if x is None else f"{x:+.3f}"


def pval(p, n=None) -> str:
    if p is None:
        return "–"
    if p == 0.0:
        return f"&lt; {1 / n:.4f}" if n else "&lt; 0.0001"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def verdict(p_holm, interval) -> str:
    if p_holm is None or interval is None:
        return ""
    if p_holm < 0.05 and (interval[0] > 0 or interval[1] < 0):
        return "<span class='badge up'>real gain</span>" if interval[0] > 0 else "<span class='badge down'>real loss</span>"
    return "<span class='badge none'>no clear change</span>"


def esc(text) -> str:
    return html.escape(str(text))


class Table:
    """A table whose summary rows open their seed rows when clicked."""

    counter = 0

    def __init__(self, headers, cls: str = ""):
        self.headers, self.cls, self.rows = headers, cls, []

    def add(self, cells, children=None, label_cls: str = ""):
        self.rows.append((cells, children or [], label_cls))

    def render(self) -> str:
        out = [f"<div class='scroll'><table class='{self.cls}'><thead><tr>"]
        out += [f"<th>{h}</th>" for h in self.headers]
        out.append("</tr></thead><tbody>")
        for cells, children, label_cls in self.rows:
            if children:
                Table.counter += 1
                gid = f"g{Table.counter}"
                out.append(f"<tr class='agg {label_cls}' data-g='{gid}'>" + "".join(
                    f"<td>{'<span class=tw></span>' if i == 0 else ''}{c}</td>" for i, c in enumerate(cells)) + "</tr>")
                for child in children:
                    out.append(f"<tr class='seed' data-p='{gid}' hidden>" + "".join(f"<td>{c}</td>" for c in child) + "</tr>")
            else:
                out.append(f"<tr class='{label_cls}'>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        out.append("</tbody></table></div>")
        return "".join(out)


# --------------------------------------------------------------------------- sections

def section(sid: str, title: str, body: str, intro: str = "") -> str:
    return (f"<section id='{sid}'><h2>{esc(title)}</h2>" + (f"<p class='intro'>{intro}</p>" if intro else "")
            + body + "</section>")


def ladder_chart(d: Data, ds: str, key: str = "target_macro_f1", conds=LADDER, label="macro-F1") -> str:
    """A small SVG line chart: one line per model across the given conditions, with ± SD bars."""
    conds = [c for c in conds if c in d.conditions]
    pts = {m: [_mean_sd([d.ext(c, m, s, ds, key) for s in SEEDS]) for c in conds] for m in MODELS}
    vals = [v for m in pts for v, s in pts[m] if v is not None]
    if not vals:
        return ""
    lo, hi = max(0.0, min(vals) - 0.05), min(1.0, max(vals) + 0.05)
    w, h, left, top, bottom = 520, 260, 50, 20, 40
    x = lambda i: left + 30 + i * (w - left - 60) / max(1, len(conds) - 1)
    y = lambda v: top + (h - top - bottom) * (1 - (v - lo) / (hi - lo))
    colours = {"resnet50": "#d97706", "convnext_tiny": "#b91c1c", "vit_small": "#2563eb", "swin_tiny": "#7c3aed"}
    out = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='{esc(label)} by condition'>"]
    for k in range(6):
        v = lo + k * (hi - lo) / 5
        out.append(f"<line x1='{left}' x2='{w - 10}' y1='{y(v):.1f}' y2='{y(v):.1f}' class='grid'/>"
                   f"<text x='{left - 6}' y='{y(v) + 4:.1f}' class='axis' text-anchor='end'>{v:.2f}</text>")
    for i, c in enumerate(conds):
        out.append(f"<text x='{x(i):.1f}' y='{h - bottom + 20}' class='axis' text-anchor='middle'>{c}</text>")
    for m in MODELS:
        p = [(x(i), y(v), s) for i, (v, s) in enumerate(pts[m]) if v is not None]
        out.append(f"<polyline fill='none' stroke='{colours[m]}' stroke-width='2' points='"
                   + " ".join(f"{a:.1f},{b:.1f}" for a, b, _ in p) + "'/>")
        for a, b, s in p:
            sd = (h - top - bottom) * s / (hi - lo)
            out.append(f"<line x1='{a:.1f}' x2='{a:.1f}' y1='{b - sd:.1f}' y2='{b + sd:.1f}' stroke='{colours[m]}'/>"
                       f"<circle cx='{a:.1f}' cy='{b:.1f}' r='3.5' fill='{colours[m]}'/>")
    for j, m in enumerate(MODELS):
        out.append(f"<rect x='{left + 10 + j * 118}' y='{h - 14}' width='10' height='10' fill='{colours[m]}'/>"
                   f"<text x='{left + 24 + j * 118}' y='{h - 5}' class='axis'>{NAMES[m]}</text>")
    out.append("</svg>")
    return "".join(out)


def overview(d: Data) -> str:
    body = []
    for key, label in (("target_macro_f1", "macro-F1"), ("target_accuracy", "accuracy")):
        for ds, dname in EXTERNAL:
            conds = [c for c in LADDER if c in d.conditions]
            t = Table(["Model", "Family"] + [f"{c}" for c in conds] + [f"{conds[0]} → {conds[-1]}"])
            for m in MODELS:
                means = [_mean_sd([d.ext(c, m, s, ds, key) for s in SEEDS])[0] for c in conds]
                cells = [NAMES[m], FAMILY[m]] + [pm([d.ext(c, m, s, ds, key) for s in SEEDS]) for c in conds]
                cells.append(signed(means[-1] - means[0]) if None not in (means[0], means[-1]) else "–")
                kids = [[f"seed {s}", ""] + [f3(d.ext(c, m, s, ds, key)) for c in conds] + [""] for s in SEEDS]
                t.add(cells, kids)
            body.append(f"<h3>{dname}, {label} (mean ± SD of 3 seeds)</h3><div class='pair'>{t.render()}"
                        f"{ladder_chart(d, ds, key, label=label)}</div>")
    return section("overview", "Overview: the condition ladder", "".join(body),
                   "The main ladder, C0 → C1 → C2 → C3, on the two external test sets. Click a model row to see "
                   "its three seeds. The line chart shows seed means with ± one standard deviation.")


def condition_tables(d: Data) -> str:
    body = []
    for cond in d.conditions:
        n = {ds: (d.summary.get((cond, "dec014", "full", ds, MODELS[0])) or {}).get("n_target") for ds, _ in EXTERNAL}
        t = Table(["Model", "PV val F1", "PV test F1", "PV test acc", "PlantDoc F1", "PlantDoc acc",
                   "PlantDoc gap (F1)", "Field-PV F1", "Field-PV acc", "Field-PV gap (F1)"])
        for m in MODELS:
            seeds = d.seeds(cond, m)
            if not seeds:
                continue
            row = [f"<b>{NAMES[m]}</b>", pm([d.pv(cond, m, s, "pv_val", "macro_f1") for s in seeds]),
                   pm([d.pv(cond, m, s, "pv_test", "macro_f1") for s in seeds]),
                   pm([d.pv(cond, m, s, "pv_test", "accuracy") for s in seeds])]
            for ds, _ in EXTERNAL:
                e = d.summary.get((cond, "dec014", "full", ds, m), {})
                row += [pm([d.ext(cond, m, s, ds, "target_macro_f1") for s in seeds]) + ci(e.get("target_macro_f1_ci")),
                        pm([d.ext(cond, m, s, ds, "target_accuracy") for s in seeds]),
                        pm([d.ext(cond, m, s, ds, "gap_macro_f1") for s in seeds]) + ci(e.get("gap_macro_f1_ci"))]
            kids = []
            for s in seeds:
                rid = d.ext(cond, m, s, "plantdoc", "run_id")
                kid = [f"seed {s} <span class='rid'>{esc(rid)}</span>", f3(d.pv(cond, m, s, "pv_val", "macro_f1")),
                       f3(d.pv(cond, m, s, "pv_test", "macro_f1")), f3(d.pv(cond, m, s, "pv_test", "accuracy"))]
                for ds, _ in EXTERNAL:
                    kid += [f3(d.ext(cond, m, s, ds, "target_macro_f1")), f3(d.ext(cond, m, s, ds, "target_accuracy")),
                            f3(d.ext(cond, m, s, ds, "gap_macro_f1"))]
                kids.append(kid)
            t.add(row, kids)
        body.append(f"<h3 id='cond-{cond}'>{cond}: {esc(COND_DESC[cond])}</h3>"
                    f"<p class='note'>PlantDoc {n['plantdoc']} images (12 classes), Field-PV {n['field_pv']} "
                    f"images (15 classes); intervals are 95% bootstrap intervals of the seed-averaged score.</p>"
                    + t.render())
    return section("conditions", "Every condition, every model, every seed", "".join(body),
                   "PV = PlantVillage (split v2, all 15 classes). F1 = macro-F1, acc = accuracy. The gap is the "
                   "PlantVillage test score on the classes the external set supports, minus the external score. "
                   "PV columns need the local run records; a dash means they are not on this computer.")


def ablation_overview(d: Data) -> str:
    conds = [c for c in ABLATION if c in d.conditions]
    body = []
    for key, label in (("target_macro_f1", "macro-F1"), ("target_accuracy", "accuracy")):
        for ds, dname in EXTERNAL:
            t = Table(["Model"] + conds)
            for m in MODELS:
                t.add([NAMES[m]] + [pm([d.ext(c, m, s, ds, key) for s in SEEDS]) for c in conds],
                      [[f"seed {s}"] + [f3(d.ext(c, m, s, ds, key)) for c in conds] for s in SEEDS])
            body.append(f"<h3>{dname}, {label}</h3><div class='pair'>{t.render()}"
                        f"{ladder_chart(d, ds, key, conds=conds, label=label)}</div>")
    return section("ablation", "Component ablation: which half of C2 does the work", "".join(body),
                   "A-BR = C1 plus background replacement only; A-LR = C1 plus leaf resizing only; C2 has both. "
                   "ResNet50 and ViT-Small ran on 11–12 December (kernel version 7), ConvNeXt-Tiny and Swin-Tiny "
                   "on 15 December (version 8), with the same code.")


def comparisons(d: Data) -> str:
    body = []
    for title, data, a, b, rel in d.compare:
        n = data.get("n_resamples")
        t = Table(["Set", "Model", f"{b}", f"{a}", "Change", "95% interval", "Gap change", "p (raw)", "p (Holm)", ""])
        for ds, dname in EXTERNAL:
            for m in MODELS:
                v = data["datasets"].get(ds, {}).get("models", {}).get(m)
                if not v:
                    continue
                kids = []
                for s in SEEDS:
                    xa, xb = d.ext(a, m, s, ds, "target_macro_f1"), d.ext(b, m, s, ds, "target_macro_f1")
                    kids.append(["", f"seed {s}", f3(xb), f3(xa),
                                 signed(xa - xb) if None not in (xa, xb) else "–", "", "", "", "", ""])
                t.add([dname, NAMES[m], f3(v["external_b"]), f3(v["external_a"]), f"<b>{signed(v['external_change'])}</b>",
                       ci(v["external_change_ci"]), signed(v["gap_change"]) + " " + ci(v.get("gap_change_ci")),
                       pval(v["p_raw"], n), pval(v.get("p_holm"), n), verdict(v.get("p_holm"), v["external_change_ci"])],
                      kids)
        body.append(f"<h3>{esc(title)}</h3><p class='note'>Macro-F1, seed means. Paired bootstrap ({n:,} resamples), "
                    f"Holm across the {sum(len(x.get('models', {})) for x in data['datasets'].values())} tests of this "
                    f"comparison. Source: <code>results/v2/{esc(rel)}</code>. Seed rows pair seeds by number only "
                    f"(the two runs share nothing else).</p>" + t.render())
    return section("comparisons", "Rung against rung: changes, intervals and p-values", "".join(body),
                   "Positive change: the higher rung scores better on the external set. A negative gap change means "
                   "the gap narrowed. 'Real gain' needs Holm p &lt; 0.05 and an interval that excludes zero.")


def family(d: Data) -> str:
    body = []
    labels = {"transformers_vs_cnns": "Transformers (ViT-S, Swin-T) − CNNs (ResNet50, ConvNeXt-T)",
              "vit_small_vs_resnet50": "ViT-Small − ResNet50", "swin_tiny_vs_convnext_tiny": "Swin-Tiny − ConvNeXt-Tiny"}
    for cond, data in d.statistics.items():
        for ds, dname in EXTERNAL:
            x = data["datasets"][ds]
            t = Table(["Model", "External F1", "PV F1 (matched)", "Gap", "95% interval"])
            for m in MODELS:
                v = x["models"].get(m)
                if v:
                    t.add([NAMES[m], f3(v["external_macro_f1"]), f3(v["pv_macro_f1"]), f"<b>{f3(v['gap'])}</b>",
                           ci(v["gap_ci"])],
                          [[f"seed {s}", f3(d.ext(cond, m, s, ds, "target_macro_f1")),
                            f3(d.ext(cond, m, s, ds, "source_macro_f1")), f3(d.ext(cond, m, s, ds, "gap_macro_f1")), ""]
                           for s in SEEDS])
            c = Table(["Comparison (gap difference)", "Difference", "95% interval", "p (raw)", "p (Holm)"])
            for name, v in x["comparisons"].items():
                sig = "<span class='badge up'>differs</span>" if v["p_holm"] < 0.05 else "<span class='badge none'>no clear difference</span>"
                c.add([labels.get(name, name), f"<b>{signed(v['gap_a_minus_gap_b'])}</b>", ci(v["ci"]),
                       pval(v["p_raw"], data.get("n_resamples")), pval(v["p_holm"], data.get("n_resamples")) + " " + sig])
            body.append(f"<h3>{cond}, {dname}</h3>" + t.render() + c.render())
    return section("family", "CNNs against transformers (gap comparisons)", "".join(body),
                   "A positive difference means the first group loses more (its gap is larger). Holm across the six "
                   "comparisons of each condition. C1 has no saved family statistics.")


def _coarse_from_confusion(cm) -> dict:
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    healthy = np.isin(np.arange(15), HEALTHY)
    true_h, pred_h = cm[healthy].sum(1), cm[healthy][:, healthy].sum()
    true_d = cm[~healthy]
    sens = true_d[:, ~healthy].sum() / true_d.sum()
    spec = pred_h / cm[healthy].sum()
    same_crop = sum(cm[i, j] for i in range(15) for j in range(15) if CROP_OF[i] == CROP_OF[j])
    return {"accuracy": (cm[healthy][:, healthy].sum() + true_d[:, ~healthy].sum()) / n, "sensitivity": sens,
            "specificity": spec, "balanced_accuracy": (sens + spec) / 2, "crop_accuracy": same_crop / n,
            "fifteen_way_accuracy": np.trace(cm) / n, "n_healthy": int(true_h.sum()), "n_diseased": int(true_d.sum())}


def coarse(d: Data) -> str:
    keys = (("accuracy", "Healthy/diseased acc"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
            ("balanced_accuracy", "Balanced acc"), ("crop_accuracy", "Crop acc"), ("fifteen_way_accuracy", "15-way acc"))
    body = []
    for cond in d.conditions:
        data = d.coarse.get(cond) or {}
        t = Table(["Set", "Model"] + [k[1] for k in keys] + ["Healthy / diseased images"])
        for ds, dname in (*EXTERNAL, ("pv_test", "PlantVillage test")):
            for m in MODELS:
                summ = (data.get(ds) or {}).get(m)
                if not summ:
                    continue
                kids = []
                if ds != "pv_test":
                    per = {s: _coarse_from_confusion(d.scores[(cond, m, s, ds)]["target_confusion"])
                           for s in SEEDS if (cond, m, s, ds) in d.scores}
                    for k, _ in keys:   # the per-seed values must reproduce the saved means
                        if k in summ and per:
                            ok = abs(statistics.mean(p[k] for p in per.values()) - summ[k]["mean"]) < 1e-9
                            d.checks.append((f"coarse {cond} {ds} {m} {k}", ok))
                    kids = [["", f"seed {s}"] + [f3(p[k]) for k, _ in keys] + [""] for s, p in per.items()]
                t.add([dname, NAMES[m]] + [(f"{f3(summ[k]['mean'])} <span class='sd'>± {summ[k]['sd']:.3f}</span>"
                                            if k in summ else "–") for k, _ in keys]
                      + [f"{summ.get('n_healthy')} / {summ.get('n_diseased')}"], kids)
        body.append(f"<h3>{cond}</h3>" + t.render())
    return section("coarse", "Coarser questions: healthy or diseased, and which crop", "".join(body),
                   "Read from the same 15-class predictions. Sensitivity: diseased images called diseased. "
                   "Specificity: healthy images called healthy. Crop accuracy: the predicted class belongs to the "
                   "right crop. External sets use the scored images only (DEC-014, supported classes). Per-seed "
                   "values are recomputed from the saved confusion matrices and checked against the saved means; "
                   "PlantVillage test has no saved per-seed values.")


def per_class(d: Data) -> str:
    body = []
    for ds, dname in EXTERNAL:
        for m in MODELS:
            classes = sorted({c["class_label"] for (cond, mm, s, dd), r in d.scores.items()
                              if mm == m and dd == ds for c in r["target_per_class"]})
            conds = d.conditions
            t = Table(["Class", "Images"] + [f"{c} F1" for c in conds])
            for cl in classes:
                def vals(cond, key):
                    return [next((x[key] for x in d.scores[(cond, m, s, ds)]["target_per_class"] if x["class_label"] == cl), None)
                            for s in SEEDS if (cond, m, s, ds) in d.scores]
                support = next((x["support"] for (cond, mm, s, dd), r in d.scores.items() if mm == m and dd == ds
                                for x in r["target_per_class"] if x["class_label"] == cl), "")
                kids = [[f"seed {s}", ""] + [f3(next((x["f1"] for x in d.scores[(c, m, s, ds)]["target_per_class"]
                                                     if x["class_label"] == cl), None)) if (c, m, s, ds) in d.scores else "–"
                                            for c in conds] for s in SEEDS]
                kids.append(["precision (mean)", ""] + [f3(_mean_sd(vals(c, "precision"))[0]) for c in conds])
                kids.append(["recall (mean)", ""] + [f3(_mean_sd(vals(c, "recall"))[0]) for c in conds])
                t.add([esc(CLASS_NAMES[cl]), str(support)] + [f3(_mean_sd(vals(c, "f1"))[0]) for c in conds], kids)
            body.append(f"<details><summary>{dname}, {NAMES[m]}</summary>{t.render()}</details>")
    return section("perclass", "Per-class F1 on the external sets", "".join(body),
                   "Mean F1 of three seeds per class and condition. Open a block, then click a class for its seeds, "
                   "precision and recall. Field-PV has 8 to 37 images per class, so its per-class numbers are noisy.")


def sensitivity(d: Data) -> str:
    combos = (("dec014", "full", "Main analysis"), ("dec014", "restricted", "Restricted prediction space"),
              ("no_shared", "full", "All 23 shared photos removed"), ("no_shared", "restricted", "Both"))
    body = []
    for ds, dname in EXTERNAL:
        t = Table(["Condition", "Model"] + [c[2] for c in combos])
        for cond in d.conditions:
            for m in MODELS:
                t.add([cond, NAMES[m]] + [pm([(d.variants.get((cond, v, sp, ds, m, s)) or {}).get("target_macro_f1")
                                              for s in SEEDS]) for v, sp, _ in combos],
                      [["", f"seed {s}"] + [f3((d.variants.get((cond, v, sp, ds, m, s)) or {}).get("target_macro_f1"))
                                             for v, sp, _ in combos] for s in SEEDS])
        body.append(f"<h3>{dname}, macro-F1</h3>" + t.render())
    return section("sensitivity", "Sensitivity checks", "".join(body),
                   "Restricted space: the model may only choose among the classes the external set supports. "
                   "Shared photos: the 23 photographs present in both PlantDoc and Field-PV. Neither check changes "
                   "the order of models.")


def robustness(d: Data) -> str:
    if not d.robustness:
        return ""
    body = []
    conds = [c for c in COND_ORDER if c in d.robustness]
    pending = [c for c in COND_ORDER if c in d.conditions and c not in d.robustness]
    t = Table(["Model"] + [f"{c}" for c in conds])
    per_seed = {}
    for c in conds:
        for row in d.robustness[c]["per_run"]:
            per_seed.setdefault((c, row["model"], row["seed"]), []).append(row)

    def seed_stats(rows):
        clean = next(r["macro_f1"] for r in rows if r["corruption"] == "clean")
        cor = [r for r in rows if r["corruption"] != "clean"]
        by = {n: statistics.mean(r["macro_f1"] for r in cor if r["corruption"] == n) for n in {r["corruption"] for r in cor}}
        return {"clean": clean, "mean": statistics.mean(r["macro_f1"] for r in cor),
                **{g: statistics.mean(by[n] for n in names if n in by) for g, names in CORRUPTION_GROUPS.items()}, "by": by}

    for m in MODELS:
        t.add([NAMES[m]] + [f3(d.robustness[c]["summary"].get(m, {}).get("mean_corrupted_macro_f1")) for c in conds],
              [[f"seed {s}"] + [f3(seed_stats(per_seed[(c, m, s)])["mean"]) if (c, m, s) in per_seed else "–"
                                for c in conds] for s in SEEDS])
    body.append("<h3>Mean macro-F1 over all 60 corrupted settings</h3>" + t.render())
    for c in conds:
        tt = Table(["Model", "Clean", "Mean corrupted", "Relative drop", "Lighting", "Camera quality", "Framing"])
        for m in MODELS:
            s = d.robustness[c]["summary"].get(m)
            if not s:
                continue
            kids = []
            for seed in SEEDS:
                if (c, m, seed) in per_seed:
                    x = seed_stats(per_seed[(c, m, seed)])
                    kids.append([f"seed {seed}", f3(x["clean"]), f3(x["mean"]), pct(1 - x["mean"] / x["clean"]),
                                 f3(x["lighting"]), f3(x["camera"]), f3(x["framing"])])
            g = s["per_group"]
            tt.add([NAMES[m], f3(s["clean_macro_f1"]), f"<b>{f3(s['mean_corrupted_macro_f1'])}</b>", pct(s["relative_drop"]),
                    f3(g["lighting"]), f3(g["camera"]), f3(g["framing"])], kids)
        body.append(f"<h3>{c}: by group</h3>" + tt.render())
    for m in MODELS:
        tt = Table(["Corruption"] + conds)
        for group, names in CORRUPTION_GROUPS.items():
            for n in names:
                kids = [[f"severity {sv}"] + [f3(d.robustness[c]["summary"].get(m, {}).get("settings", {}).get(f"{n}:{sv}", {}).get("macro_f1"))
                                              for c in conds] for sv in range(1, 6)]
                tt.add([f"{n.replace('_', ' ')} <span class='rid'>{group}</span>"]
                       + [f3(d.robustness[c]["summary"].get(m, {}).get("per_corruption", {}).get(n)) for c in conds], kids)
        body.append(f"<details><summary>{NAMES[m]}: every corruption (mean over 5 severities; click for each severity)</summary>{tt.render()}</details>")
    speed = next((d.robustness[c].get("speed") for c in conds if d.robustness[c].get("speed")), None)
    if speed:
        st = Table(["Model", "ms per image (batch 1)", "images per second (batch 64)", "Parameters", "GPU"])
        for m in MODELS:
            v = speed.get(m)
            if v:
                st.add([NAMES[m], f"{v['ms_per_image_batch1']:.1f}", f"{v['images_per_second_batch64']:,.0f}",
                        f"{v.get('parameters', 0) / 1e6:.1f} M", esc(v.get("device", ""))])
        body.append("<h3>Inference speed (from the C0 robustness session)</h3>" + st.render())
    note = (f" Not yet run: {', '.join(pending)}." if pending else "")
    return section("robustness", "Simulated real-world conditions (DEC-015 tier A)", "".join(body),
                   "584 PlantVillage test images (up to 40 per class, seed 0), each damaged 12 ways at 5 strengths. "
                   "Every model sees the same damaged pixels. Macro-F1 over the 15 classes." + note)


def stress(d: Data) -> str:
    if not d.stress:
        return ""
    groups = ("original", "all", "similar", "medium", "distinct")
    t = Table(["Condition", "Model", "Original background", "All composites", "Similar colour", "Medium", "Distinct",
               "Source"])
    notes = []
    for cond in COND_ORDER:
        if cond not in d.stress:
            continue
        rel, data = d.stress[cond][0]
        if len(d.stress[cond]) > 1:
            same = all(abs(data["summary"][cond][m]["all"]["accuracy"] - o["summary"][cond][m]["all"]["accuracy"]) < 1e-12
                       for _, o in d.stress[cond][1:] for m in data["summary"][cond])
            notes.append(f"{cond} appears in {len(d.stress[cond])} stress files; repeated results "
                         f"{'identical' if same else 'DIFFER'}.")
        for m in MODELS:
            s = data["summary"][cond].get(m)
            if not s:
                continue
            seed_rows = {}
            for r in data["per_run"]:
                if r["condition"] == cond and r["model"] == m:
                    seed_rows.setdefault(r["seed"], {})[r["group"]] = r["accuracy"]
            t.add([cond, NAMES[m]] + [f"{f3(s[g]['accuracy'])} <span class='sd'>± {s[g].get('accuracy_sd', 0):.3f}</span>"
                                      if g in s else "–" for g in groups] + [f"<code>{esc(rel)}</code>"],
                  [["", f"seed {seed}"] + [f3(v.get(g)) for g in groups] + [""] for seed, v in sorted(seed_rows.items())])
    sample = next(iter(d.stress.values()))[0][1]["sample"]
    return section("stress", "Similar-colour background stress test", t.render() + "".join(f"<p class='note'>{esc(n)}</p>" for n in notes),
                   f"{sample['images']} PlantVillage test leaves, each pasted onto 10 of the 55 held-out background "
                   "photos (5,810 composites), grouped by how close the background colour is to the leaf (CIELAB "
                   "distance: similar &lt; 20, medium 20–40, distinct &gt; 40). Accuracy, mean ± SD of 3 seeds.")


def training(d: Data) -> str:
    if not d.records:
        return section("training", "Training records", "<p>No run records on this computer.</p>")
    body = []
    for cond in d.conditions:
        t = Table(["Model", "Learning rate", "Training time (min)", "Final train loss", "Final val loss",
                   "Final val acc", "PV val F1", "Resumes"])
        for m in MODELS:
            recs = [d.records[(cond, m, s)] for s in SEEDS if (cond, m, s) in d.records]
            if not recs:
                continue
            last = [r["history"][-1] for r in recs]
            loss_key = "train_disease_loss" if "train_disease_loss" in last[0] else "train_loss"
            kids = [[f"seed {r['config']['seed']} <span class='rid'>{esc(r['run_id'])}</span>",
                     f"{r['config']['lr']:g}", f"{r['train_seconds'] / 60:.0f}", f3(r["history"][-1][loss_key], 4),
                     f3(r["history"][-1].get("val_loss"), 4), f3(r["history"][-1].get("val_acc"), 4),
                     f3(r["evaluation"]["pv_val"].get("macro_f1"), 4), str(len(r.get("resumes", [])))
                     + f" <span class='rid'>{esc((r.get('code') or {}).get('commit', '')[:7])} · ckpt "
                       f"{esc(r.get('checkpoint', {}).get('sha256', '')[:12])}</span>"] for r in recs]
            t.add([NAMES[m], f"{recs[0]['config']['lr']:g}", pm([r["train_seconds"] / 60 for r in recs], 0),
                   pm([x[loss_key] for x in last], 4), pm([x.get("val_loss") for x in last], 4),
                   pm([x.get("val_acc") for x in last], 4), pm([r["evaluation"]["pv_val"].get("macro_f1") for r in recs], 4),
                   str(sum(len(r.get("resumes", [])) for r in recs))], kids)
        body.append(f"<h3>{cond}</h3>" + t.render())
    c3 = [(m, s, d.records[("C3", m, s)]) for m in MODELS for s in SEEDS if ("C3", m, s) in d.records]
    if c3:
        t = Table(["Model", "Species loss (ep 1 → 20)", "Orthogonal loss (ep 1 → 20)", "Paper's largest |cos| (ep 20)",
                   "Mean |cos| (ep 20)", "Valid channels", "Skipped steps", "Peak GPU (GB)", "Species head crop acc (PV val)"])
        for m in MODELS:
            rs = [r for mm, s, r in c3 if mm == m]

            def row(r):
                h = r["history"]
                return [f"{h[0]['train_species_loss']:.3f} → {h[-1]['train_species_loss']:.4f}",
                        f"{h[0]['train_coc_loss']:.3f} → {h[-1]['train_coc_loss']:.3f}", f3(h[-1]["coc_max_abs_cosine"]),
                        f3(h[-1]["coc_mean_abs_cosine"]), f"{h[-1]['coc_valid_channels']:.0f}",
                        str(sum(e.get("skipped_steps", 0) for e in h)),
                        f"{max(e.get('peak_gpu_mb', 0) for e in h) / 1024:.1f}",
                        f3(r["evaluation"]["pv_val"]["species_head"]["crop_accuracy"], 4)]
            ep20 = lambda k: f"{statistics.mean(x['history'][-1][k] for x in rs):.4f}"
            t.add([NAMES[m], f"→ {ep20('train_species_loss')}", f"→ {ep20('train_coc_loss')}",
                   ep20("coc_max_abs_cosine"), ep20("coc_mean_abs_cosine"), "", "", "",
                   pm([x["evaluation"]["pv_val"]["species_head"]["crop_accuracy"] for x in rs], 4)],
                  [[f"seed {r['config']['seed']}"] + row(r) for r in rs])
        body.append("<h3>C3 training diagnostics (DEC-016)</h3><p class='note'>Summary rows give epoch-20 means; "
                    "click for each seed. The paper's largest |cosine| is logged, never trained on.</p>" + t.render())
    return section("training", "Training records", "".join(body),
                   "From each run's record: 20 epochs, batch 32, AdamW, warm-up then cosine schedule. For C3 the "
                   "train loss shown is the disease term alone, comparable with C0 to C2.")


def lr_check(d: Data) -> str:
    if not d.lrcheck:
        return ""
    t = Table(["Model", "Learning rate", "Final val loss", "Final val acc", "PV val F1", "Minutes", "Chosen"])
    for m in MODELS:
        rows = sorted((r for r in d.lrcheck if r["model"] == m), key=lambda r: float(r["lr"]))
        chosen = (d.lrchoice.get(m) or {}).get("lr")
        for r in rows:
            mark = "<span class='badge up'>chosen</span>" if chosen is not None and abs(float(r["lr"]) - chosen) < 1e-12 else ""
            t.add([NAMES[m], f"{float(r['lr']):g}", f3(float(r["final_val_loss"]), 4), f3(float(r["final_val_acc"]), 4),
                   f3(float(r["pv_val_macro_f1"]), 4), f"{float(r['train_minutes']):.1f}", mark])
    return section("lrcheck", "Learning-rate check (LR-1, tuning only)", t.render(),
                   "Seed 41, C0 recipe, 10 epochs, PlantVillage validation only. Rule: lowest final validation loss.")


def smoke(d: Data) -> str:
    if not d.smoke:
        return ""
    t = Table(["Run", "Epochs", "Train images", "Seconds per epoch", "Peak GPU (MB)", "PV val F1", "File"])
    for r in d.smoke:
        h = r.get("history", [])
        t.add([esc(r["run_id"]), str(len(h)), str(r.get("data", {}).get("train_images", "")),
               ", ".join(f"{e['seconds']:.0f}" for e in h), ", ".join(f"{e['peak_gpu_mb']:.0f}" for e in h if "peak_gpu_mb" in e),
               f3((r.get("evaluation", {}).get("pv_val") or {}).get("macro_f1")), f"<code>{esc(r['_file'])}</code>"])
    return section("smoke", "Smoke runs (code checks, not results)", t.render(),
                   "S-K1 (9 December) checked the pipeline on Kaggle; S-C3 (27 December) checked the C3 code on the GPU.")


def paper(d: Data) -> str:
    rows = {}
    for cond in ("C1", "C2", "C3"):
        for m in MODELS:
            for s in SEEDS:
                rec = d.records.get((cond, m, s))
                npz = os.path.join(rec["_folder"], "outputs", "field_pv.npz") if rec else None
                if npz and os.path.isfile(npz):
                    with np.load(npz) as z:
                        rows.setdefault((cond, m), {})[s] = float((z["logits"].argmax(1) == z["labels"]).mean())
    if not rows:
        return ""
    t = Table(["Model", "C1 (like the paper's baseline)", "C2", "C3 (like the paper's full method)"])
    t.add(["<b>Gui et al. (2021), ResNet50, one run</b>", f"<b>{pct(PAPER['ours_baseline'])}</b>", "–",
           f"<b>{pct(PAPER['ours_full'])}</b>"])
    for m in MODELS:
        t.add([NAMES[m]] + [pct(_mean_sd(list(rows.get((c, m), {}).values()))[0]) for c in ("C1", "C2", "C3")],
              [[f"seed {s}"] + [pct(rows.get((c, m), {}).get(s)) for c in ("C1", "C2", "C3")] for s in SEEDS])
    return section("paper", "Against the paper (Field-PV accuracy, like for like)", t.render(),
                   f"Accuracy on all 227 Field-PV images of our 15 classes (no DEC-014 exclusion), the paper's measure. "
                   f"The paper's figures are counted from its per-class table (Table 3) for these classes; its headline "
                   f"is {pct(PAPER['headline_baseline'])} → {pct(PAPER['headline_full'])} on all 38 classes. Its "
                   f"settings were partly chosen on Field-PV and it reports one run, so this is a reference, not a test.")


CSS = """
:root{--bg:#f7f7f5;--fg:#1c1f23;--muted:#5f6670;--card:#fff;--line:#e3e4e1;--acc:#1f6f5c;--seed:#f1f4f2;
--up:#166534;--upbg:#dcfce7;--down:#991b1b;--downbg:#fee2e2;--nbg:#eef0f2}
@media (prefers-color-scheme:dark){:root{--bg:#121417;--fg:#e6e8eb;--muted:#9aa3ad;--card:#1a1d21;--line:#2b3036;
--acc:#5fbf9f;--seed:#20252b;--up:#86efac;--upbg:#14301f;--down:#fca5a5;--downbg:#3a1717;--nbg:#262b31}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg)}
nav{position:fixed;top:0;left:0;bottom:0;width:230px;overflow:auto;padding:18px 14px;border-right:1px solid var(--line);background:var(--card)}
nav a{display:block;color:var(--fg);text-decoration:none;padding:3px 6px;border-radius:6px;font-size:14px}
nav a:hover{background:var(--seed)}nav .sub{padding-left:18px;color:var(--muted);font-size:13px}
main{margin-left:230px;padding:24px 34px 80px;max-width:1500px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:21px;margin:42px 0 6px;padding-top:10px;border-top:2px solid var(--line)}
h3{font-size:16px;margin:24px 0 6px}.intro{color:var(--muted);max-width:980px}.note{color:var(--muted);font-size:13px;margin:4px 0 8px}
.scroll{overflow-x:auto;margin:6px 0 14px}table{border-collapse:collapse;background:var(--card);font-size:13.5px;min-width:520px}
th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{background:var(--seed);font-weight:600;position:sticky;top:0}th:first-child,td:first-child{text-align:left}
td:nth-child(2){text-align:left}tr.agg{cursor:pointer}tr.agg:hover td{background:var(--seed)}
tr.seed td{background:var(--seed);color:var(--muted);font-size:12.5px}
.tw::before{content:"▸";display:inline-block;width:14px;color:var(--acc)}tr.open .tw::before{content:"▾"}
.sd,.ci,.rid{color:var(--muted);font-size:12px}.ci{margin-left:4px}.rid{margin-left:6px}
.badge{font-size:11.5px;padding:2px 7px;border-radius:999px;margin-left:4px}.up{color:var(--up);background:var(--upbg)}
.down{color:var(--down);background:var(--downbg)}.none{color:var(--muted);background:var(--nbg)}
.pair{display:flex;gap:22px;align-items:flex-start;flex-wrap:wrap}.chart{width:520px;max-width:100%;background:var(--card);border:1px solid var(--line);border-radius:8px}
.chart .grid{stroke:var(--line)}.chart .axis{fill:var(--muted);font-size:11px}
details{margin:8px 0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 12px}
summary{cursor:pointer;font-weight:600}.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:14px 0}
.controls button{font:inherit;margin:0 6px 6px 0;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
code{font-size:12px}dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 14px}dt{font-weight:600}dd{margin:0}
"""

JS = """
function setRow(r,open){r.classList.toggle('open',open);document.querySelectorAll('tr.seed[data-p="'+r.dataset.g+'"]').forEach(s=>s.hidden=!open);}
document.querySelectorAll('tr.agg').forEach(r=>r.addEventListener('click',()=>setRow(r,!r.classList.contains('open'))));
document.getElementById('openall').onclick=()=>{document.querySelectorAll('details').forEach(x=>x.open=true);document.querySelectorAll('tr.agg').forEach(r=>setRow(r,true));};
document.getElementById('closeall').onclick=()=>{document.querySelectorAll('tr.agg').forEach(r=>setRow(r,false));document.querySelectorAll('details').forEach(x=>x.open=false);};
"""


def _git_state() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return f"{commit}{' (with uncommitted changes)' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def status_box(d: Data) -> str:
    rows = []
    for cond in d.conditions:
        n = sum(len(d.seeds(cond, m)) for m in MODELS)
        rec = sum(1 for k in d.records if k[0] == cond)
        rows.append(f"<dt>{cond}</dt><dd>{esc(COND_DESC[cond])}: {n} runs scored"
                    + (f", {rec} run records on this computer" if rec != n else "") + "</dd>")
    pending = [c for c in COND_ORDER if c in d.conditions and c not in d.robustness]
    stress_pending = [c for c in COND_ORDER if c in d.conditions and c not in d.stress and c not in ("A-BR", "A-LR")]
    rows.append("<dt>Not yet available</dt><dd>" + "; ".join(
        x for x in ([f"robustness test of {', '.join(pending)}"] if pending else [])
        + ([f"stress test of {', '.join(stress_pending)}"] if stress_pending else [])
        + ["task 5.14 (each C3 part alone)", "vision-language comparison", "calibration", "attribution maps"]) + "</dd>")
    return "<div class='box'><dl>" + "".join(rows) + "</dl></div>"


def build(results: str = RESULTS) -> tuple[str, Data]:
    Table.counter = 0
    d = Data(results)
    parts = [overview(d), condition_tables(d), ablation_overview(d), comparisons(d), family(d), coarse(d),
             per_class(d), sensitivity(d), robustness(d), stress(d), paper(d), training(d), lr_check(d), smoke(d)]
    bad = [name for name, ok in d.checks if not ok]
    if bad:
        raise ValueError(f"Per-seed values do not reproduce the saved means: {bad[:5]}")
    nav = [("overview", "Overview: the ladder"), ("conditions", "Every condition and seed")]
    nav += [(f"cond-{c}", c) for c in d.conditions]
    nav += [("ablation", "Component ablation"), ("comparisons", "Rung against rung"), ("family", "CNNs vs transformers"),
            ("coarse", "Healthy/diseased, crop"), ("perclass", "Per-class F1"), ("sensitivity", "Sensitivity checks"),
            ("robustness", "Simulated real-world"), ("stress", "Background stress test"), ("paper", "Against the paper"),
            ("training", "Training records"), ("lrcheck", "Learning-rate check"), ("smoke", "Smoke runs"),
            ("definitions", "Definitions")]
    present = {p.split("id='", 1)[1].split("'", 1)[0] for p in parts if p} | {f"cond-{c}" for c in d.conditions} | {"definitions"}
    nav_html = "".join(f"<a href='#{i}' class='{'sub' if i.startswith('cond-') else ''}'>{esc(t)}</a>"
                       for i, t in nav if i in present)
    definitions = section("definitions", "Definitions and rules", """
<dl>
<dt>Macro-F1</dt><dd>F1 (balance of precision and recall) for each class, then the plain average over classes. Every class counts equally, so hard, rare classes pull it down. The project's main measure.</dd>
<dt>Accuracy</dt><dd>Share of images classified correctly. Large classes dominate it. Gui et al. (2021) report only this.</dd>
<dt>Gap</dt><dd>PlantVillage test score on the classes the external set supports, minus the external score (macro-F1). Smaller is better.</dd>
<dt>Mean ± SD</dt><dd>Average of the three seeds (41, 42, 43) and their sample standard deviation: how much training varies.</dd>
<dt>95% interval</dt><dd>Paired bootstrap of the test images (PlantVillage: leaf groups), stratified by class, seed-averaged, 2,000 or 10,000 resamples. It shows test-sample uncertainty; seeds are reported separately.</dd>
<dt>Holm p</dt><dd>Two-sided bootstrap p-value corrected for the number of tests in the same comparison. A p-value shown as "&lt; 0.0001" means no resample crossed zero.</dd>
<dt>Scored images</dt><dd>PlantDoc 1,015 images of 12 classes; Field-PV 221 images of 15 classes. Six photographs labelled differently in the two sets are left out (DEC-014); classes need at least 5 images.</dd>
<dt>Prediction space</dt><dd>Main analysis: the model chooses among all 15 classes. Restricted: only the classes the external set supports (a sensitivity check).</dd>
<dt>Not included</dt><dd>EfficientNet-B0 (dropped from the study, DEC-004 amendment); the March 2026 protocol-v1 benchmark (historical, leaky split; see EVIDENCE.md, H-P2).</dd>
</dl>""")
    now = datetime.now(timezone.utc).astimezone().strftime("%d %B %Y, %H:%M")
    page = f"""<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>All results: cross-dataset generalisation</title>
<style>{CSS}</style></head><body><nav><b>All results</b>{nav_html}</nav><main>
<h1>All results</h1>
<p class="intro">Evaluating cross-dataset generalisation of CNNs and Vision Transformers for crop leaf disease
classification (protocol v2). Generated {esc(now)} from repository commit {esc(_git_state())} by
<code>python -m src.results_html</code>. Every number comes from a saved artefact under <code>results/v2/</code>;
nothing here is a new computation of a model.</p>
<div class="controls"><button id="openall">Open every seed row</button><button id="closeall">Close all</button>
<span class="note">Or click any row with ▸ to see its three runs.</span></div>
{status_box(d)}
{''.join(parts)}{definitions}
</main><script>{JS}</script></body></html>
"""
    return page, d


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, help="HTML file to write")
    p.add_argument("--results", default=RESULTS, help="results folder (default: results/v2)")
    args = p.parse_args(argv)
    page, d = build(args.results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(page)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}: {len(page) / 1024:.0f} KB; conditions {', '.join(d.conditions)}; "
          f"{len(d.records)} run records; {len(d.checks)} consistency checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
