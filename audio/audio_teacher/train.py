"""Train the Matcha CNN with resampling and validation-based model selection."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import AudioConfig, MATERIAL_CLASSES, ModelConfig
from .data import ImpactAudioDataset, find_examples, optional_examples, stratified_train_val_split
from .model import ImpactCNN


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> EpochMetrics:
    model.train(optimizer is not None)
    losses, correct, count = [], 0, 0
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
    # Released Matcha selects by the unweighted mean of batch losses.
    return EpochMetrics(float(np.mean(losses)), correct / count)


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
    dataset = ImpactAudioDataset(examples, audio, training=training,
                                 augment=training and not args.no_augment)
    if training and len(dataset) < 2:
        raise ValueError("Training requires at least two examples")
    if training and len(dataset) % args.batch_size == 1:
        sampler = MergedBatchSampler(len(dataset), args.batch_size, args.seed)
        return DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                      num_workers=args.num_workers,
                      generator=torch.Generator().manual_seed(args.seed))


def train(args) -> dict:
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("epochs must be positive and batch-size must be at least 2")
    seed_everything(args.seed)
    classes = MATERIAL_CLASSES
    audio = AudioConfig()
    config = ModelConfig()
    training = find_examples(args.data_root, "train", classes)
    testing = optional_examples(args.data_root, "test", classes)
    selection = optional_examples(args.data_root, "valid", classes)
    if not selection:
        training, selection = stratified_train_val_split(training, args.val_fraction, args.seed)
    selection_split = "valid"
    train_loader = make_loader(training, audio, args, training=True)
    selection_loader = make_loader(selection, audio, args)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ImpactCNN(4, audio, config).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_loss, stale, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer)
        selection_metrics = run_epoch(model, selection_loader, loss_fn, device)
        record = {"epoch": epoch, "train": asdict(train_metrics), selection_split: asdict(selection_metrics)}
        history.append(record)
        print(json.dumps(record), flush=True)
        if selection_metrics.loss < best_loss:
            best_loss, stale = selection_metrics.loss, 0
            torch.save({
                "format_version": 2, "classes": list(classes),
                "audio_config": audio.to_dict(), "model_config": config.to_dict(),
                "model_state": model.state_dict(), "epoch": epoch,
                "selection_split": selection_split,
                "selection_metrics": asdict(selection_metrics), "temperature": 1.0,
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
        "augmentation": "disabled ablation" if args.no_augment else "Matcha released transforms",
    }
    if testing:
        from .evaluate import evaluate_model
        result["test"] = evaluate_model(model, make_loader(testing, audio, args), device,
                                        classes, checkpoint["temperature"])
    output.with_suffix(output.suffix + ".metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/matcha"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/matcha_project.pt"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=0, help="0 disables early stopping (released setting)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--no-augment", action="store_true", help="Ablation only; differs from released training")
    parser.add_argument("--calibrate", action="store_true", help="Optional temperature calibration using validation predictions")
    return parser


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
