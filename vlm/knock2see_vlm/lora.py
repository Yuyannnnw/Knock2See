"""LoRA student: Qwen3-VL-2B with LoRA adapters and a material head, trained online.

This is the proposal's optional "lightweight LoRA adapters" variant of the visual student.
It plugs into the same knock / pseudo-label loop as the frozen-feature head
(``learning.run_student``), so every probe, target and control option applies unchanged.

- Representation: the language backbone's normalized final state at the last prompt token
  (the same definition as ``features.py``'s ``<view>_last``), for the chosen image view.
- Trainable: LoRA adapters on the language model's attention projections (q, k, v, o) and a
  linear head after a parameter-free LayerNorm. Qwen's own weights, including the vision
  encoder, stay frozen. The head starts at zero, so predictions are uniform until the first
  update, exactly like the frozen-feature head.
- Updates warm-start: each ``fit`` takes ``steps_per_update`` AdamW steps on mini-batches
  sampled from the whole accepted buffer, instead of refitting from scratch.
- Optional ensemble (``heads`` > 1): several linear heads share the adapters. Each head starts
  from its own random weights, and each accepted cup trains a fixed random half of the heads
  (bootstrap, at least one head per cup); the adapters learn from all heads. Predictions are
  the heads' mean probability; ``predict_stream_members`` gives every head's own probabilities
  (for ``learning.Config.uncertainty == "disagreement"``). ``heads=1`` is the single
  zero-initialized head, unchanged.
"""
import argparse
import gc
import hashlib
import json
import shutil
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from .features import CROP_BOX, FEATURE_DEFINITION, views
from .metrics_log import JsonlLog
from .predictor import MATERIALS, build_prompt

LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"


class LoraStudent:
    def __init__(self, stream_images, test_images, *, val_images=None, model=None, processor=None,
                 model_id="Qwen/Qwen3-VL-2B-Instruct", device="cuda:0", local_files_only=False,
                 rank=8, alpha=16, dropout=0.05, lr=1e-4, head_lr=1e-3, weight_decay=0.01,
                 steps_per_update=30, batch_size=8, eval_batch_size=16, heads=1, seed=0):
        for name, value in (("rank", rank), ("steps_per_update", steps_per_update),
                            ("batch_size", batch_size), ("eval_batch_size", eval_batch_size),
                            ("heads", heads)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        import torch
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(seed)
        if model is None:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, local_files_only=local_files_only).to(device)
        self.torch, self.processor = torch, processor
        model.requires_grad_(False)
        self.model = get_peft_model(model, LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS,
            bias="none"))
        self.backbone = self.model.base_model.model.model  # Qwen3VLModel with adapters injected
        self.device = next(self.model.parameters()).device
        hidden = model.config.text_config.hidden_size
        self.norm = torch.nn.LayerNorm(hidden, elementwise_affine=False).to(self.device)
        self.heads = heads
        self.head = torch.nn.Linear(hidden, heads * len(MATERIALS)).to(self.device)
        if heads == 1:
            torch.nn.init.zeros_(self.head.weight)
            torch.nn.init.zeros_(self.head.bias)
        # ensemble heads keep nn.Linear's random start, so they differ where no cup has trained them
        self.bootstrap_rng = np.random.default_rng([seed, 7])
        self.bootstrap = {}   # stream index -> 0/1 mask over heads, drawn once per cup
        self.lora_params = [p for p in self.model.parameters() if p.requires_grad]
        if not self.lora_params:
            raise ValueError("No LoRA parameters were created; check LORA_TARGETS")
        self.optimizer = torch.optim.AdamW(
            [{"params": self.lora_params, "lr": lr},
             {"params": list(self.head.parameters()), "lr": head_lr}],
            weight_decay=weight_decay)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": build_prompt()}]}]
        self.prefix = processor.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True)
        self.stream_images, self.test_images = list(stream_images), list(test_images)
        self.val_images = None if val_images is None else list(val_images)
        self.steps_per_update, self.batch_size = steps_per_update, batch_size
        self.eval_batch_size = eval_batch_size
        self.rng = np.random.default_rng([seed, 5])
        self.updates, self.last_loss = 0, None
        self.settings = {"model_id": model_id, "rank": rank, "alpha": alpha, "dropout": dropout,
                         "lr": lr, "head_lr": head_lr, "weight_decay": weight_decay,
                         "steps_per_update": steps_per_update, "batch_size": batch_size,
                         "targets": LORA_TARGETS,
                         "trainable_lora_parameters": int(sum(p.numel() for p in self.lora_params)),
                         "model_commit": getattr(model.config, "_commit_hash", None),
                         "versions": {name: version(name) for name in
                                      ("torch", "torchvision", "transformers", "peft")},
                         "classes": list(MATERIALS), "prompt": build_prompt(),
                         "feature_definition": FEATURE_DEFINITION, "crop_box": list(CROP_BOX),
                         "head_norm": {"type": "LayerNorm", "eps": self.norm.eps},
                         "eval_batch_size": eval_batch_size}
        if heads > 1:
            self.settings["heads"] = heads
            self.settings["ensemble"] = {"head_init": "nn.Linear default (random)",
                                         "bootstrap": "each cup trains a fixed random half of the "
                                                      "heads (p 0.5, at least one)",
                                         "prediction": "mean of head probabilities"}

    def _logits(self, images):
        inputs = self.processor(text=[self.prefix] * len(images), images=images,
                                return_tensors="pt").to(self.device)
        output = self.backbone(**inputs, use_cache=False, return_dict=True)
        return self.head(self.norm(output.last_hidden_state[:, -1].float()))

    def _member_probs(self, images):
        """Every head's probabilities, shape (images, heads, classes); uniform before any update."""
        if self.updates == 0:
            return np.full((len(images), self.heads, len(MATERIALS)), 1.0 / len(MATERIALS))
        torch = self.torch
        self.model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(images), self.eval_batch_size):
                logits = self._logits(images[start:start + self.eval_batch_size])
                logits = logits.view(len(logits), self.heads, len(MATERIALS))
                chunks.append(torch.softmax(logits, dim=2).double().cpu().numpy())
        return np.concatenate(chunks)

    def _predict(self, images):
        return self._member_probs(images).mean(1)

    def predict_stream(self, i):
        return self._predict([self.stream_images[i]])[0]

    def predict_stream_members(self, i):
        return self._member_probs([self.stream_images[i]])[0]

    def _bootstrap_mask(self, index):
        if index not in self.bootstrap:
            mask = np.zeros(self.heads)
            while not mask.any():
                mask = (self.bootstrap_rng.random(self.heads) < 0.5).astype(np.float32)
            self.bootstrap[index] = mask
        return self.bootstrap[index]

    def predict_test(self):
        return self._predict(self.test_images)

    def predict_val(self):
        if self.val_images is None:
            raise ValueError("No val images were given")
        return self._predict(self.val_images)

    def fit(self, indices, targets):
        torch = self.torch
        indices, targets = list(indices), np.asarray(targets, dtype=np.float32)
        losses = []
        self.model.train()
        for _ in range(self.steps_per_update):
            pick = self.rng.choice(len(indices), size=min(self.batch_size, len(indices)),
                                   replace=False)
            logits = self._logits([self.stream_images[indices[k]] for k in pick])
            target = torch.as_tensor(targets[pick], device=self.device)
            if self.heads == 1:
                loss = -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()
            else:   # each head: mean loss over its bootstrap share of the batch; then mean over heads
                logp = torch.log_softmax(logits.view(len(pick), self.heads, len(MATERIALS)), dim=2)
                per_head = -(target[:, None, :] * logp).sum(2)
                mask = torch.as_tensor(np.stack([self._bootstrap_mask(indices[k]) for k in pick]),
                                       device=self.device)
                loss = ((per_head * mask).sum(0) / mask.sum(0).clamp(min=1)).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.last_loss = float(loss.detach())
            losses.append(self.last_loss)
        self.model.eval()
        self.updates += 1
        return losses

    def state(self):
        return {**self.settings, "updates": self.updates, "last_loss": self.last_loss}

    def save(self, directory):
        directory = Path(directory)
        self.model.save_pretrained(directory / "adapter")
        self.torch.save({"head": self.head.state_dict(), "settings": self.settings},
                        directory / "head.pt")


def parse_mix(text):
    """"glass=1400,ceramic=200,..." -> {material: count}; every material at most once."""
    mix = {}
    for part in text.split(","):
        material, _, count = part.partition("=")
        material = material.strip()
        if material not in MATERIALS or material in mix or not count.strip().isdigit():
            raise ValueError(f"Bad --stream-mix entry {part!r}: use material=count, e.g. glass=1400")
        mix[material] = int(count)
    return mix


def load_split(dataset, cue_strength, view, split, limit=None, mix=None):
    """Images (chosen view) and labels for one cue strength and split, sorted by index.
    ``mix`` ({material: count}) keeps the first ``count`` cups (by index) of each listed
    material and drops unlisted materials, e.g. for an imbalanced stream."""
    records = [json.loads(line) for line in (Path(dataset) / "manifest.jsonl").read_text().splitlines()]
    records = sorted((r for r in records
                      if abs(r["cue_strength"] - cue_strength) < 1e-9 and r["split"] == split),
                     key=lambda r: r["index"])
    if mix is not None:
        picked = []
        for material, count in mix.items():
            pool = [r for r in records if r["material"] == material]
            if count > len(pool):
                raise ValueError(f"{split}: asked for {count} {material} cups, the dataset has {len(pool)}")
            picked += pool[:count]
        records = sorted(picked, key=lambda r: r["index"])
    if limit is not None:
        # First N cups overall; materials interleave by index, so N divisible by 4 is balanced.
        if limit < 1:
            raise ValueError("limit must be positive")
        records = records[:limit]
    if not records:
        raise ValueError(f"No {split} records with cue strength {cue_strength}")
    images = [views(Image.open(r["image"]).convert("RGB"))[view] for r in records]
    labels = np.array([MATERIALS.index(r["material"]) for r in records])
    return images, labels


def main():
    from .learning import add_online_arguments, config_from_args, run_seed, teacher_factory
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cue-strength", type=float, required=True)
    parser.add_argument("--view", choices=("full", "crop"), default="crop")
    add_online_arguments(parser)
    parser.add_argument("--update-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--steps-per-update", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--heads", type=int, default=1,
                        help="ensemble heads on the shared adapters (1 = the single head); "
                             "prediction = their mean, --uncertainty disagreement needs >= 2")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit-stream", type=int, help="smoke test: first N stream cups")
    parser.add_argument("--limit-test", type=int, help="smoke test: first N test cups")
    parser.add_argument("--limit-val", type=int, help="smoke test: first N val cups")
    parser.add_argument("--stream-mix", help="stream cups per material, e.g. "
                        "glass=1400,ceramic=200,metal=200,plastic=200 (first N by index; default: all)")
    parser.add_argument("--metrics", type=Path, help="append live training events (JSONL) here; "
                        "scripts/wandb_follow.py streams them to wandb")
    parser.add_argument("--run-name", help="run name for --metrics (default: --out's file stem)")
    parser.add_argument("--save-dir", type=Path, help="save each seed's adapter and head here")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.uncertainty == "disagreement" and args.heads < 2:
        parser.error("--uncertainty disagreement needs --heads >= 2")
    mix = parse_mix(args.stream_mix) if args.stream_mix else None
    stream_images, stream_y = load_split(args.dataset, args.cue_strength, args.view, "stream",
                                         args.limit_stream, mix)
    test_images, test_y = load_split(args.dataset, args.cue_strength, args.view, "test",
                                     args.limit_test)
    try:
        val_images, val_y = load_split(args.dataset, args.cue_strength, args.view, "val",
                                       args.limit_val)
    except ValueError:  # dataset rendered without --val-per-material
        val_images, val_y = None, None
    manifest = Path(args.dataset) / "manifest.jsonl"
    result = {"student": "lora", "dataset": str(args.dataset), "cue_strength": args.cue_strength,
              "view": args.view, "stream": len(stream_y), "test": len(test_y),
              "val": 0 if val_y is None else len(val_y), "stream_mix": mix,
              "stream_per_material": {m: int((stream_y == k).sum()) for k, m in enumerate(MATERIALS)},
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "teacher_splits": args.teacher_splits,
              "teacher_training_clips_allowed": args.allow_teacher_training_clips, "runs": []}
    if args.heads > 1:
        result["heads"] = args.heads
    metrics = JsonlLog(args.metrics) if args.metrics else None
    run_name = args.run_name or Path(args.out).stem
    for seed in args.seeds:
        config = config_from_args(args, seed, update_every=args.update_every,
                                  eval_every=args.eval_every)

        def log_factory(phase, seed=seed, config=config):
            if metrics is None:
                return None
            return metrics.run(f"{run_name}_s{seed}_{phase}", group=run_name, config={
                **asdict(config), "phase": phase, "probe_arg": args.probe,
                "dataset": str(args.dataset), "cue_strength": args.cue_strength,
                "view": args.view, "stream": len(stream_y), "test": len(test_y),
                "val": result["val"], "stream_mix": args.stream_mix,
                "teacher_splits": args.teacher_splits, "model": args.model,
                "rank": args.rank, "lr": args.lr, "head_lr": args.head_lr,
                "steps_per_update": args.steps_per_update, "batch_size": args.batch_size,
                "heads": args.heads})
        make_teacher = teacher_factory(args, seed)
        result["teacher_accuracy"] = make_teacher().accuracy()
        students = []

        def make_student():
            # Release the previous student (e.g. the matched reference) before loading.
            students.clear()
            gc.collect()
            students.append(LoraStudent(
                stream_images, test_images, val_images=val_images, model_id=args.model,
                device=args.device,
                local_files_only=args.local_files_only, rank=args.rank, lr=args.lr,
                head_lr=args.head_lr, steps_per_update=args.steps_per_update,
                batch_size=args.batch_size, heads=args.heads, seed=seed))
            students[-1].settings["view"] = args.view  # so saved artifacts record the view
            return students[-1]

        def checkpoint_factory(phase, seed=seed):
            # Keep the best-val student of each phase: save it whenever val accuracy beats every
            # earlier point (the first maximum wins, as in learning.best_val_point).
            if args.save_dir is None or val_y is None:
                return None
            best = {"val_accuracy": None}
            target = args.save_dir / f"seed{seed}" / f"best_val_{phase}"
            staging = target.with_name(target.name + ".tmp")
            for old in (target, staging):   # a folder left by an earlier run must not look valid
                shutil.rmtree(old, ignore_errors=True)

            def on_checkpoint(point):
                if point["episode"] > 0 and (best["val_accuracy"] is None
                                             or point["val_accuracy"] > best["val_accuracy"]):
                    best["val_accuracy"] = point["val_accuracy"]
                    # write a complete folder first, then swap it in, so a kill never leaves a mix
                    shutil.rmtree(staging, ignore_errors=True)
                    students[-1].save(staging)
                    keep = ("episode", "knocks", "val_accuracy", "test_accuracy",
                            "val_per_class_accuracy", "test_per_class_accuracy")
                    (staging / "best_val.json").write_text(json.dumps(
                        {"seed": seed, "phase": phase, "config": asdict(config),
                         **{k: point[k] for k in keep if k in point}}, indent=1))
                    shutil.rmtree(target, ignore_errors=True)
                    staging.rename(target)
            return on_checkpoint

        run = run_seed(make_student, make_teacher, stream_y, test_y, config,
                       matched_random=args.probe == "matched_random",
                       matched_errors=args.probe == "matched_errors",
                       matched_material=args.probe == "matched_material", val_y=val_y,
                       log_factory=log_factory, checkpoint_factory=checkpoint_factory)
        if args.save_dir:
            students[-1].save(args.save_dir / f"seed{seed}")
        result["runs"].append(run)
        print(json.dumps({"seed": seed, **run["summary"]}), flush=True)
        students.clear()
        gc.collect()
    with open(args.out, "w") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
    if metrics is not None:
        metrics.done()


if __name__ == "__main__":
    main()
