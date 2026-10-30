"""Train the Matcha CNN with resampling and validation-based model selection."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import AudioConfig, MATERIAL_CLASSES, ModelConfig
from .data import ImpactAudioDataset, find_examples, optional_examples, stratified_train_val_split, object_validation_fold
from .model import ImpactCNN


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    macro_f1: float = 0.0
    per_class_recall: dict = field(default_factory=dict)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> EpochMetrics:
    model.train(optimizer is not None)
    losses, correct, count = [], 0, 0
    confusion = None
    with torch.set_grad_enabled(optimizer is not None):
        for waveforms, labels in loader:
            labels = labels.to(device)
            logits = model(waveforms.to(device))
            loss = loss_fn(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            losses.append(loss.detach().item())
            correct += int((logits.argmax(1) == labels).sum())
            count += labels.numel()
            classes = logits.shape[1]
            current = torch.bincount((labels * classes + logits.argmax(1)).detach().cpu(),
                                     minlength=classes * classes).reshape(classes, classes)
            confusion = current if confusion is None else confusion + current
    # Released Matcha selects by the unweighted mean of batch losses.
    tp = confusion.diag().float()
    recall = tp / confusion.sum(1).clamp_min(1)
    f1 = 2 * tp / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return EpochMetrics(float(np.mean(losses)), correct / count, float(f1.mean()),
                        {name: float(recall[i]) for i, name in enumerate(MATERIAL_CLASSES)})


def selection_key(metrics, criterion):
    return (-metrics.macro_f1, metrics.loss) if criterion == "macro_f1" else (metrics.loss,)


def collect_logits(model, loader, device):
    logits_list, labels_list = [], []
    model.eval()
    with torch.inference_mode():
        for waveforms, labels in loader:
            logits_list.append(model(waveforms.to(device)).cpu())
            labels_list.append(labels)
    return torch.cat(logits_list), torch.cat(labels_list)


def select_temperature(logits, labels) -> float:
    candidates = torch.logspace(np.log10(0.25), np.log10(4.0), steps=61)
    losses = torch.stack([nn.functional.cross_entropy(logits / t, labels) for t in candidates])
    return float(candidates[int(losses.argmin())])


class MergedBatchSampler:
    """Keep every sample when dense BatchNorm would receive a singleton."""
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size = size, batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        indices = torch.randperm(self.size, generator=self.generator).tolist()
        batches = [indices[i:i + self.batch_size] for i in range(0, self.size, self.batch_size)]
        if len(batches[-1]) == 1:
            last = batches.pop()
            batches[-1].extend(last)
        return iter(batches)

    def __len__(self):
        count = (self.size + self.batch_size - 1) // self.batch_size
        return count - int(self.size % self.batch_size == 1)


def make_loader(examples, audio, args, *, training=False):
    mode = "none" if args.no_augment else args.augmentation
    dataset = ImpactAudioDataset(examples, audio, training=training,
                                 augment=training and mode != "none",
                                 cache_audio=args.cache_audio, augmentation_mode=mode)
    if training and len(dataset) < 2:
        raise ValueError("Training requires at least two examples")
    if training and len(dataset) % args.batch_size == 1:
        sampler = MergedBatchSampler(len(dataset), args.batch_size, args.seed)
        return DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                      num_workers=args.num_workers,
                      generator=torch.Generator().manual_seed(args.seed))


def train(args) -> dict:
    output = Path(args.output)
    if output.exists() or output.with_suffix(output.suffix + ".metrics.json").exists():
        raise FileExistsError(f"Training output already exists; choose a new --output: {output}")
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("epochs must be positive and batch-size must be at least 2")
    seed_everything(args.seed)
    classes = MATERIAL_CLASSES
    audio = AudioConfig(normalization=args.normalization, peak_target=args.peak_target, crop_mode=args.crop_mode)
    config = ModelConfig()
    training = find_examples(args.data_root, "train", classes)
    testing = optional_examples(args.data_root, "test", classes)
    selection = optional_examples(args.data_root, "valid", classes)
    if not selection:
        training, selection = stratified_train_val_split(training, args.val_fraction, args.seed)
    training, selection = object_validation_fold(training, selection, args.validation_fold)
    selection_split = "valid"
    train_loader = make_loader(training, audio, args, training=True)
    selection_loader = make_loader(selection, audio, args)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ImpactCNN(4, audio, config).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if args.selection_metric == "macro_f1" else "min", factor=args.lr_factor, patience=args.lr_patience,
        min_lr=1e-6,
    ) if args.scheduler == "plateau" else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_key, stale, history = None, 0, []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer)
        selection_metrics = run_epoch(model, selection_loader, loss_fn, device)
        record = {"epoch": epoch, "train": asdict(train_metrics), selection_split: asdict(selection_metrics),
                  "learning_rate": optimizer.param_groups[0]["lr"]}
        if scheduler is not None:
            scheduler.step(selection_metrics.macro_f1 if args.selection_metric == "macro_f1" else selection_metrics.loss)
        history.append(record)
        print(json.dumps(record), flush=True)
        key = selection_key(selection_metrics, args.selection_metric)
        if best_key is None or key < best_key:
            best_key, stale = key, 0
            torch.save({
                "format_version": 2, "classes": list(classes),
                "audio_config": audio.to_dict(), "model_config": config.to_dict(),
                "model_state": model.state_dict(), "epoch": epoch,
                "selection_split": selection_split,
                "selection_metrics": asdict(selection_metrics), "temperature": 1.0,
                "selection_metric": args.selection_metric,
                "training_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "splits": {"train": [str(e.path) for e in training],
                           selection_split: [str(e.path) for e in selection],
                           "test": [str(e.path) for e in testing]},
            }, output)
        else:
            stale += 1
        if args.patience and stale >= args.patience:
            break
    checkpoint = torch.load(output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    if args.calibrate:
        logits, labels = collect_logits(model, selection_loader, device)
        checkpoint["temperature"] = select_temperature(logits, labels)
        torch.save(checkpoint, output)
    result = {
        "checkpoint": str(output),
        "selection_split": selection_split, "best_epoch": checkpoint["epoch"],
        "best_selection": checkpoint["selection_metrics"],
        "temperature": checkpoint["temperature"],
        "num_train": len(training), "num_selection": len(selection),
        "num_test": len(testing), "history": history,
        "test_used_for_selection": False,
        "audio_config": audio.to_dict(),
        "validation_fold": args.validation_fold,
        "selection_metric": args.selection_metric,
        "test_evaluated": not args.skip_test and bool(testing),
        "augmentation": "none" if args.no_augment else args.augmentation,
    }
    if testing and not args.skip_test:
        from .evaluate import evaluate_model
        result["test"] = evaluate_model(model, make_loader(testing, audio, args), device,
                                        classes, checkpoint["temperature"])
    output.with_suffix(output.suffix + ".metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/realimpact"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/audio_teacher.pt"),
                        help="New checkpoint destination; existing checkpoints are never overwritten")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=20, help="0 disables early stopping")
    parser.add_argument("--normalization", choices=("peak", "none"), default="peak",
                        help="Peak scaling is stored in the checkpoint; none reproduces the unscaled frontend")
    parser.add_argument("--peak-target", type=float, default=0.5)
    parser.add_argument("--crop-mode", choices=("onset", "random_early"), default="onset",
                        help="Preserve the pre-aligned impact at sample 0; random_early randomly offsets training crops")
    parser.add_argument("--augmentation", choices=("light", "full", "none"), default="light")
    parser.add_argument("--selection-metric", choices=("macro_f1", "loss"), default="loss",
                        help="macro_f1 maximizes validation F1 with loss as tie-breaker")
    parser.add_argument("--scheduler", choices=("plateau", "none"), default="plateau")
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--cache-audio", action="store_true", help="Cache raw WAVs in RAM; random augmentation still runs each epoch")
    parser.add_argument("--skip-test", action="store_true", help="Validation-only experiment; leave test unopened until model selection")
    parser.add_argument("--validation-fold", type=int, choices=tuple(range(7)), default=0,
                        help="0 uses original split; 1-6 rotate a RealImpact training object per class into validation (test stays fixed)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--no-augment", action="store_true", help="Ablation only; differs from released training")
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True,
                        help="Fit temperature on validation predictions (default: enabled)")
    return parser


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
