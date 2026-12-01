"""Evaluate a saved teacher and report full four-class metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ImpactAudioDataset, find_examples
from .inference import AudioTeacher


def collect_logits(model, loader, device):
    logits_list, labels_list = [], []
    model.eval()
    with torch.inference_mode():
        for waveforms, labels in loader:
            logits_list.append(model(waveforms.to(device)).cpu())
            labels_list.append(labels)
    return torch.cat(logits_list), torch.cat(labels_list)


def evaluate_model(model, loader, device, classes, temperature=1.0):
    logits, labels = collect_logits(model, loader, device)
    logits = logits / temperature
    probs = logits.softmax(1)
    predictions = probs.argmax(1)
    confusion = torch.zeros(len(classes), len(classes), dtype=torch.long)
    for truth, predicted in zip(labels.tolist(), predictions.tolist()):
        confusion[truth, predicted] += 1
    tp = confusion.diag().float()
    recall = tp / confusion.sum(1).clamp_min(1)
    precision = tp / confusion.sum(0).clamp_min(1)
    f1 = 2 * tp / (confusion.sum(1) + confusion.sum(0)).clamp_min(1)
    return {
        "count": len(labels), "correct": int((predictions == labels).sum()),
        "accuracy": float((predictions == labels).float().mean()),
        "nll": float(torch.nn.functional.cross_entropy(logits, labels)),
        "macro_f1": float(f1.mean()),
        "classes": list(classes), "confusion_matrix": confusion.tolist(),
        "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                           "f1": float(f1[i]), "support": int(confusion[i].sum())}
                      for i, c in enumerate(classes)},
        "mean_confidence": float(probs.max(1).values.mean()),
        "mean_entropy": float(-(probs * probs.clamp_min(1e-12).log()).sum(1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/audio_teacher.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/realimpact"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    teacher = AudioTeacher.from_checkpoint(args.checkpoint, device=args.device)
    examples = find_examples(args.data_root, args.split, teacher.classes)
    loader = DataLoader(ImpactAudioDataset(examples, teacher.audio_config), batch_size=args.batch_size)
    result = evaluate_model(teacher.model, loader, teacher.device, teacher.classes, teacher.temperature)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    result.update({"split": args.split, "seed": args.seed,
                   "checkpoint": str(args.checkpoint),
                   "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   "preprocessing": teacher.audio_config.preprocessing,
                   "test_used_for_selection": checkpoint.get("selection_split") == "test"})
    serialized = json.dumps(result, indent=2)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n")


if __name__ == "__main__":
    main()
