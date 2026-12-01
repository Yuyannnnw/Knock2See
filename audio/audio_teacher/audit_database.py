"""Audit a frozen teacher over the active RealImpact simulator recording pool."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from .data import ImpactAudioDataset, find_examples
from .distributions import prediction_rows, summarize_probabilities, write_html
from .inference import AudioTeacher
from .evaluate import collect_logits


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def annotate(row):
    """Flags describe review criteria, not ground-truth probability calibration."""
    material = row["true_material"]
    family = ("ceramic", "glass") if material in ("ceramic", "glass") else (material,)
    row["confidence"] = row[f"p_{row['predicted_material']}"]
    row["plausible_family_probability"] = sum(row[f"p_{c}"] for c in family)
    row["outside_family_top1"] = row["predicted_material"] not in family
    row["outside_family_mass_gt_50pct"] = row["plausible_family_probability"] < 0.5
    row["true_probability_lt_25pct"] = row["true_material_probability"] < 0.25
    row["confident_wrong_ge_80pct"] = not row["top1_correct"] and row["confidence"] >= 0.8
    row["confident_outside_family_ge_80pct"] = row["outside_family_top1"] and row["confidence"] >= 0.8
    row["review_flag"] = any(row[k] for k in (
        "outside_family_top1", "outside_family_mass_gt_50pct",
        "true_probability_lt_25pct", "confident_wrong_ge_80pct"))
    return row


def metrics(rows, classes):
    p = torch.tensor([[r[f"p_{c}"] for c in classes] for r in rows], dtype=torch.float64)
    y = torch.tensor([classes.index(r["true_material"]) for r in rows])
    result = summarize_probabilities(p, y, classes)
    confusion = [[0] * len(classes) for _ in classes]
    for row in rows:
        confusion[classes.index(row["true_material"])][classes.index(row["predicted_material"])]+=1
    result["confusion_matrix"] = confusion
    result["simulation_diagnostics"] = {}
    for material in ("all", *classes):
        subset = rows if material == "all" else [r for r in rows if r["true_material"] == material]
        if not subset:
            continue
        stats = {"count": len(subset)}
        for key in ("outside_family_top1", "outside_family_mass_gt_50pct",
                    "true_probability_lt_25pct", "confident_wrong_ge_80pct",
                    "confident_outside_family_ge_80pct", "review_flag"):
            count = sum(r[key] for r in subset)
            stats[key] = {"count": count, "fraction": count / len(subset)}
        stats["mean_plausible_family_probability"] = float(np.mean([
            r["plausible_family_probability"] for r in subset]))
        stats["family_probability_quantiles"] = dict(zip(
            ("p05", "p50", "p95"), np.quantile([
                r["plausible_family_probability"] for r in subset], [.05, .5, .95]).tolist()))
        result["simulation_diagnostics"][material] = stats
    return result


def audit(args):
    root, output = args.data_root, args.output_dir
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    teacher = AudioTeacher.from_checkpoint(args.checkpoint, device=args.device)
    classes = list(teacher.classes)
    manifest_path = root / "clips.csv"
    manifest_hash = digest(manifest_path)
    checkpoint_hash = digest(args.checkpoint)
    with manifest_path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    manifest = {r["path"]: r for r in records}
    examples = [e for split in ("train", "valid", "test") for e in find_examples(root, split, classes)]
    paths = [str(e.path.relative_to(root)) for e in examples]
    if len(records) != 8000 or len(manifest) != 8000 or len(paths) != 8000 or set(paths) != set(manifest):
        raise ValueError("Expected exactly 8,000 active WAVs matching the manifest")
    hashes, objects = set(), defaultdict(set)
    for example, path in zip(examples, paths):
        row = manifest[path]
        if (row["material"] != classes[example.label] or
                Path(path).parts[:2] != (row["material"], row["split"])):
            raise ValueError(f"Path/label mismatch: {path}")
        waveform, rate = sf.read(example.path, dtype="float32")
        sha = hashlib.sha256(waveform.tobytes()).hexdigest()
        if (rate != 22050 or waveform.shape != (22050,) or
                sf.info(example.path).subtype != "FLOAT" or
                not np.isfinite(waveform).all() or not np.any(waveform) or
                sha != row["sha256_float32"] or sha in hashes):
            raise ValueError(f"Invalid or duplicate waveform: {path}")
        hashes.add(sha)
        objects[row["object_id"]].add(row["split"])
    counts = Counter((r["material"], r["split"]) for r in records)
    if any(counts[c, s] != n for c in classes for s, n in (("train", 1600), ("valid", 200), ("test", 200))):
        raise ValueError("Unexpected split quotas")
    if any(len(s) != 1 for s in objects.values()):
        raise ValueError("Object overlap between splits")
    print("Verified 8,000 unique active waveforms and disjoint object assignments", flush=True)
    loader = DataLoader(ImpactAudioDataset(examples, teacher.audio_config), batch_size=args.batch_size)
    logits, labels = collect_logits(teacher.model, loader, teacher.device)
    probabilities = (logits.double() / teacher.temperature).softmax(1)
    rows = prediction_rows(probabilities, labels, classes, examples, root)
    for row in rows:
        source = manifest[row["path"]]
        row.update(split=source["split"], object_id=source["object_id"],
                   waveform_sha256=source["sha256_float32"])
        annotate(row)
    # Confirm batch inference agrees with the single-clip API used by the simulator.
    selected = [next(i for i, row in enumerate(rows) if row["split"] == s and row["true_material"] == c)
                for s in ("train", "valid", "test") for c in classes]
    max_error = 0.0
    for i in selected:
        single = teacher.predict_proba(examples[i].path)
        error = float(np.max(np.abs(single - probabilities[i].numpy())))
        max_error = max(max_error, error)
        if error > 1e-5:
            raise ValueError("Batch and single-recording probabilities disagree")
    if digest(args.checkpoint) != checkpoint_hash or digest(manifest_path) != manifest_hash:
        raise ValueError("Checkpoint or manifest changed during audit")

    context = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
        "data_root": str(root), "manifest_sha256": manifest_hash,
        "temperature": teacher.temperature, "preprocessing": teacher.audio_config.to_dict(),
        "scope": "Fixed database simulation audit; includes training data; not an unseen-audio benchmark.",
        "sampling": "Uniform recordings conditional on material; overall metrics weight each of four materials equally.",
        "integrity": {"active_recordings": len(rows), "unique_verified_waveform_hashes": len(hashes),
                      "physical_objects": len(objects), "object_splits_disjoint": True,
                      "single_clip_checks": len(selected), "max_single_vs_batch_probability_error": max_error},
        "diagnostic_definitions": {
            "plausible_family": "Ceramic/glass share a family; metal and plastic each form their own family.",
            "thresholds": "25%, 50%, and 80% are descriptive review thresholds, not fitted acceptance criteria.",
            "review_flag": "Outside-family top prediction, over 50% outside-family mass, true probability below 25%, or incorrect prediction at confidence >=80%.",
        },
    }
    summary = {**metrics(rows, classes), **context, "split": "all"}
    summary["per_split"] = {s: metrics([r for r in rows if r["split"] == s], classes)
                            for s in ("train", "valid", "test")}
    object_summary = {}
    for obj in sorted(objects):
        subset = [r for r in rows if r["object_id"] == obj]
        object_summary[obj] = {"material": subset[0]["true_material"], "split": subset[0]["split"],
                               **metrics(subset, classes)}
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_json(output / "per_object.json", object_summary)
    write_csv(output / "predictions.csv", rows)
    flagged = sorted((r for r in rows if r["review_flag"]),
                     key=lambda r: (r["plausible_family_probability"], r["true_material_probability"]))
    write_csv(output / "flagged_predictions.csv", flagged, fields=list(rows[0]))
    write_html(output / "report.html", summary, rows)
    for split, stats in summary["per_split"].items():
        folder = output / split
        folder.mkdir()
        subset = [r for r in rows if r["split"] == split]
        split_summary = {**stats, **context, "split": split}
        write_json(folder / "summary.json", split_summary)
        write_csv(folder / "predictions.csv", subset)
        write_html(folder / "report.html", split_summary, subset)
    write_report(output / "audit.md", summary, object_summary)
    print(json.dumps({"output": str(output), "count": len(rows), "top1": summary["top1_accuracy"],
                      "top2": summary["top2_accuracy"], "nll": summary["nll"],
                      "diagnostics": summary["simulation_diagnostics"]}, indent=2))
    return summary


def write_report(path, summary, objects):
    lines = ["# Soft teacher: full-database audit", "", summary["scope"], "",
             "Sampling assumption: " + summary["sampling"], "",
             f"Checkpoint: `{summary['checkpoint']}`; temperature: {summary['temperature']:.6f}.", "",
             "All 8,000 active WAVs were verified against manifest hashes; backup WAVs are excluded.", "",
             "## Mean probabilities under material-conditioned sampling", "",
             "| True material | P(ceramic) | P(glass) | P(metal) | P(plastic) | Top-1 | Top-2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for c, stats in summary["per_true_material"].items():
        values = [*stats["mean_probabilities"].values(), stats["top1_accuracy"], stats["top2_accuracy"]]
        lines.append(f"| {c} | " + " | ".join(f"{x:.2%}" for x in values) + " |")
    lines += ["", "## By split", "", "| Split | Clips | Top-1 | Top-2 | NLL | Brier |",
              "|---|---:|---:|---:|---:|---:|"]
    for split, s in summary["per_split"].items():
        lines.append(f"| {split} | {s['count']} | {s['top1_accuracy']:.2%} | {s['top2_accuracy']:.2%} | {s['nll']:.4f} | {s['brier_score_sum_over_classes']:.4f} |")
    lines += ["", "## Simulator-specific diagnostics", "",
              summary["diagnostic_definitions"]["plausible_family"], "",
              summary["diagnostic_definitions"]["thresholds"], "",
              "| Material | Clips | Mean family probability | Outside-family top-1 | P(true) <25% | Wrong with confidence >=80% |",
              "|---|---:|---:|---:|---:|---:|"]
    for c, s in summary["simulation_diagnostics"].items():
        lines.append(f"| {c} | {s['count']} | {s['mean_plausible_family_probability']:.2%} | " +
                     " | ".join(f"{s[k]['count']} ({s[k]['fraction']:.2%})" for k in
                                ("outside_family_top1", "true_probability_lt_25pct", "confident_wrong_ge_80pct")) + " |")
    lines += ["", "## Objects ranked by lowest mean plausible-family probability", "",
              "| Object | Split | Clips | Mean P(true) | Mean family probability | Outside-family top-1 |",
              "|---|---|---:|---:|---:|---:|"]
    for obj, s in sorted(objects.items(), key=lambda item: item[1]["simulation_diagnostics"]["all"]["mean_plausible_family_probability"]):
        d = s["simulation_diagnostics"]["all"]
        lines.append(f"| {obj} | {s['split']} | {s['count']} | {s['per_true_material'][s['material']]['mean_true_probability']:.2%} | {d['mean_plausible_family_probability']:.2%} | {d['outside_family_top1']['count']} |")
    lines += ["", "## Artifacts and interpretation", "",
              "- [Interactive full-pool report](report.html)",
              "- [Per-recording evaluation results](predictions.csv)",
              "- [Flagged recordings](flagged_predictions.csv): review candidates, not automatic exclusions.",
              "- [Complete summary](summary.json), including distributions, quantiles, flags and split breakdowns.",
              "- [Per-object summary](per_object.json)",
              "- Split reports: [train](train/report.html), [validation](valid/report.html), [test](test/report.html).", "",
              "No recordings were filtered or changed. These descriptive probabilities do not establish calibration.",
              ""]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/audio_teacher.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/realimpact"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/full_database_audit"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
