"""Inspect full material probabilities by true class and by individual recording."""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ImpactAudioDataset, find_examples
from .inference import AudioTeacher
from .evaluate import collect_logits


def summarize_probabilities(probabilities, labels, classes):
    p = torch.as_tensor(probabilities, dtype=torch.float64).detach().cpu()
    labels = torch.as_tensor(labels, dtype=torch.long).cpu()
    if p.ndim != 2 or p.shape != (len(labels), len(classes)) or not len(labels):
        raise ValueError("Expected nonempty [recordings, classes] probabilities and matching labels")
    if not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and between zero and one")
    if not torch.allclose(p.sum(1), torch.ones(len(p), dtype=p.dtype), atol=1e-6):
        raise ValueError("Each probability vector must sum to one")
    if (labels < 0).any() or (labels >= len(classes)).any():
        raise ValueError("Label outside the class range")
    # Stable ordering makes ties agree with argmax's first-class convention.
    order = p.argsort(dim=1, descending=True, stable=True)
    ranks = (order == labels[:, None]).long().argmax(1) + 1
    true_p = p[torch.arange(len(p)), labels]
    log_p = p.clamp_min(torch.finfo(p.dtype).tiny).log()
    targets = torch.nn.functional.one_hot(labels, len(classes))
    result = {
        "count": len(p), "classes": list(classes),
        "top1_accuracy": float((ranks == 1).double().mean()),
        "top2_accuracy": float((ranks <= 2).double().mean()),
        "nll": float(-log_p[torch.arange(len(p)), labels].mean()),
        "brier_score_sum_over_classes": float(((p - targets) ** 2).sum(1).mean()),
        "mean_probability_matrix": [], "per_true_material": {},
    }
    for i, name in enumerate(classes):
        mask = labels == i
        n = int(mask.sum())
        mean = p[mask].mean(0).tolist() if n else None
        result["mean_probability_matrix"].append(mean)
        if not n:
            result["per_true_material"][name] = {"count": 0}
            continue
        counts, edges = np.histogram(true_p[mask].numpy(), bins=np.linspace(0, 1, 21))
        result["per_true_material"][name] = {
            "count": n, "mean_probabilities": dict(zip(classes, mean)),
            "std_probabilities": dict(zip(classes, p[mask].std(0, unbiased=False).tolist())),
            "top1_accuracy": float((ranks[mask] == 1).double().mean()),
            "top2_accuracy": float((ranks[mask] <= 2).double().mean()),
            "mean_true_probability": float(true_p[mask].mean()),
            "true_probability_quantiles": dict(zip(("p05", "p25", "p50", "p75", "p95"),
                torch.quantile(true_p[mask], torch.tensor([.05, .25, .5, .75, .95], dtype=p.dtype)).tolist())),
            "true_class_rank_counts": {str(k): int((ranks[mask] == k).sum())
                                       for k in range(1, len(classes) + 1)},
            "second_choice_counts": {c: int((order[mask, 1] == j).sum())
                                     for j, c in enumerate(classes)},
            "true_probability_histogram": {"edges": edges.tolist(), "counts": counts.tolist()},
        }
    return result


def prediction_rows(probabilities, labels, classes, examples, root):
    p = torch.as_tensor(probabilities).cpu()
    order = p.argsort(dim=1, descending=True, stable=True)
    rows = []
    for index, example in enumerate(examples):
        label = int(labels[index])
        rank = int((order[index] == label).long().argmax()) + 1
        rows.append({
            "path": str(example.path.relative_to(root)), "true_material": classes[label],
            "predicted_material": classes[int(order[index, 0])],
            "second_material": classes[int(order[index, 1])],
            **{f"p_{c}": float(p[index, j]) for j, c in enumerate(classes)},
            "true_material_probability": float(p[index, label]), "true_material_rank": rank,
            "top1_correct": rank == 1, "top2_correct": rank <= 2,
        })
    return rows


def write_html(path, summary, rows):
    classes = summary["classes"]
    e = html.escape
    matrix = "<tr><th>True material</th>" + "".join(f"<th>P({e(c)})</th>" for c in classes)
    matrix += "<th>Top-1</th><th>Top-2</th></tr>"
    histograms = []
    for c in classes:
        stats = summary["per_true_material"][c]
        if not stats["count"]:
            continue
        matrix += f"<tr><th>{e(c)} (n={stats['count']})</th>"
        matrix += "".join(f'<td style="background:rgba(44,120,210,{v:.4f})">{v:.1%}</td>'
                          for v in stats["mean_probabilities"].values())
        matrix += f"<td>{stats['top1_accuracy']:.1%}</td><td>{stats['top2_accuracy']:.1%}</td></tr>"
        hist = stats["true_probability_histogram"]
        peak = max(max(hist["counts"]), 1)
        bars = "".join(f'<div class="bar" style="height:{100*n/peak:.2f}%" '
                       f'title="P(true) {hist["edges"][j]:.2f}–{hist["edges"][j+1]:.2f}: {n} clips"></div>'
                       for j, n in enumerate(hist["counts"]))
        histograms.append(f'<div><b>{e(c)}</b><div class="hist">{bars}</div><small>0 → P(true material) → 1; highest bin: {peak} clips</small></div>')
    payload = json.dumps(rows).replace("<", "\\u003c")
    class_json = json.dumps(classes).replace("<", "\\u003c")
    template = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Audio teacher probability distributions</title><style>
body{font:15px system-ui;max-width:1200px;margin:32px auto;padding:0 18px;color:#182336}
table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border:1px solid #ccd4de;padding:9px;text-align:right}
th:first-child,td:first-child{text-align:left}select,input{font:inherit;margin:6px;padding:7px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:24px}
.hist{height:120px;display:flex;align-items:flex-end;gap:2px;margin:12px 0;border-bottom:1px solid #aaa}
.bar{flex:1;background:#367bc4;min-height:1px}.scroll{overflow:auto;max-height:600px}small{color:#526172}
</style><h1>Audio teacher: full probability distributions</h1>
<p id="context"></p><p>@@METRICS@@</p>
<h2>Mean probability by true material</h2><p>Rows group recordings by ground truth; each row sums to 100%.
Top-2 counts the true material appearing in either of the two highest-probability positions.</p>
<table>@@MATRIX@@</table><p>These averages are not a confusion matrix and can hide variation between clips.
Probability values alone do not establish calibration or robustness on new objects.</p>
<h2>Distribution of probability assigned to the true material</h2><div class="cards">@@HISTOGRAMS@@</div>
<h2>Individual recordings</h2><p>Filter, search for an object, or sort to inspect uncertain and incorrect cases.
The complete underlying values are also in <a href="predictions.csv">predictions.csv</a>.</p>
<select id="truth"><option value="">All true materials</option></select>
<select id="filter"><option value="all">All recordings</option><option value="errors">Top-1 errors</option><option value="misses">Top-2 misses</option></select>
<select id="sort"><option value="path">Sort by path</option><option value="low">Lowest P(true) first</option><option value="high">Highest P(true) first</option></select>
<input id="search" placeholder="Search object or filename" aria-label="Search filename"><p id="count"></p>
<div class="scroll"><table><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table></div>
<script>const data=@@DATA@@, classes=@@CLASSES@@;
const $=id=>document.getElementById(id);
classes.forEach(c=>{const o=document.createElement('option');o.value=c;o.textContent=c;$('truth').appendChild(o);});
['Recording','True','First','Second',...classes.map(c=>'P('+c+')'),'True rank'].forEach(t=>{const th=document.createElement('th');th.textContent=t;$('head').appendChild(th);});
function render(){let rows=data.filter(r=>(!$('truth').value||r.true_material===$('truth').value)&&r.path.toLowerCase().includes($('search').value.toLowerCase())&&($('filter').value==='all'||($('filter').value==='errors'&&!r.top1_correct)||($('filter').value==='misses'&&!r.top2_correct)));
rows.sort((a,b)=>$('sort').value==='low'?a.true_material_probability-b.true_material_probability:$('sort').value==='high'?b.true_material_probability-a.true_material_probability:a.path.localeCompare(b.path));
$('rows').replaceChildren();for(const r of rows){const tr=document.createElement('tr');for(const v of [r.path,r.true_material,r.predicted_material,r.second_material,...classes.map(c=>(100*r['p_'+c]).toFixed(2)+'%'),r.true_material_rank]){const td=document.createElement('td');td.textContent=String(v);tr.appendChild(td);}$('rows').appendChild(tr);}$('count').textContent=rows.length+' / '+data.length+' recordings';}
for(const id of ['truth','filter','sort','search'])$(id).addEventListener('input',render);
$('context').textContent=@@CONTEXT@@;render();</script></html>"""
    metrics = (f"Top-1: {summary['top1_accuracy']:.2%} · Top-2: {summary['top2_accuracy']:.2%} · "
               f"NLL: {summary['nll']:.4f} · Brier (sum over classes): {summary['brier_score_sum_over_classes']:.4f}")
    context = json.dumps(f"Checkpoint: {summary.get('checkpoint', '')} | Split: {summary.get('split', '')} | {summary['count']} recordings").replace("<", "\\u003c")
    for marker, value in (("@@METRICS@@", metrics), ("@@MATRIX@@", matrix),
                          ("@@HISTOGRAMS@@", "".join(histograms)), ("@@DATA@@", payload),
                          ("@@CLASSES@@", class_json), ("@@CONTEXT@@", context)):
        template = template.replace(marker, value)
    path.write_text(template, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/audio_teacher.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/realimpact"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/distributions"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    teacher = AudioTeacher.from_checkpoint(args.checkpoint, device=args.device)
    examples = find_examples(args.data_root, args.split, teacher.classes)
    loader = DataLoader(ImpactAudioDataset(examples, teacher.audio_config), batch_size=args.batch_size)
    logits, labels = collect_logits(teacher.model, loader, teacher.device)
    probabilities = (logits.double() / teacher.temperature).softmax(1)
    summary = summarize_probabilities(probabilities, labels, teacher.classes)
    summary.update(checkpoint=str(args.checkpoint), data_root=str(args.data_root), split=args.split,
                   temperature=teacher.temperature, preprocessing=teacher.audio_config.to_dict())
    rows = prediction_rows(probabilities, labels, teacher.classes, examples, args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output_dir / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_html(args.output_dir / "report.html", summary, rows)
    print(json.dumps(summary, indent=2))
    print(f"Report: {args.output_dir / 'report.html'}")


if __name__ == "__main__":
    main()
