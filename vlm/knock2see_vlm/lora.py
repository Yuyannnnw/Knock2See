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
"""
import argparse
import gc
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from .features import CROP_BOX, FEATURE_DEFINITION, views
from .predictor import MATERIALS, build_prompt

LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"


class LoraStudent:
    def __init__(self, stream_images, test_images, *, model=None, processor=None,
                 model_id="Qwen/Qwen3-VL-2B-Instruct", device="cuda:0", local_files_only=False,
                 rank=8, alpha=16, dropout=0.05, lr=1e-4, head_lr=1e-3, weight_decay=0.01,
                 steps_per_update=30, batch_size=8, eval_batch_size=16, seed=0):
        for name, value in (("rank", rank), ("steps_per_update", steps_per_update),
                            ("batch_size", batch_size), ("eval_batch_size", eval_batch_size)):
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
        self.head = torch.nn.Linear(hidden, len(MATERIALS)).to(self.device)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)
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

    def _logits(self, images):
        inputs = self.processor(text=[self.prefix] * len(images), images=images,
                                return_tensors="pt").to(self.device)
        output = self.backbone(**inputs, use_cache=False, return_dict=True)
        return self.head(self.norm(output.last_hidden_state[:, -1].float()))

    def _predict(self, images):
        if self.updates == 0:
            return np.full((len(images), len(MATERIALS)), 1.0 / len(MATERIALS))
        torch = self.torch
        self.model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(images), self.eval_batch_size):
                logits = self._logits(images[start:start + self.eval_batch_size])
                chunks.append(torch.softmax(logits, dim=1).double().cpu().numpy())
        return np.concatenate(chunks)

    def predict_stream(self, i):
        return self._predict([self.stream_images[i]])[0]

    def predict_test(self):
        return self._predict(self.test_images)

    def fit(self, indices, targets):
        torch = self.torch
        indices, targets = list(indices), np.asarray(targets, dtype=np.float32)
        self.model.train()
        for _ in range(self.steps_per_update):
            pick = self.rng.choice(len(indices), size=min(self.batch_size, len(indices)),
                                   replace=False)
            logits = self._logits([self.stream_images[indices[k]] for k in pick])
            target = torch.as_tensor(targets[pick], device=self.device)
            loss = -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.last_loss = float(loss.detach())
        self.model.eval()
        self.updates += 1

    def state(self):
        return {**self.settings, "updates": self.updates, "last_loss": self.last_loss}

    def save(self, directory):
        directory = Path(directory)
        self.model.save_pretrained(directory / "adapter")
        self.torch.save({"head": self.head.state_dict(), "settings": self.settings},
                        directory / "head.pt")


def load_split(dataset, cue_strength, view, split, limit=None):
    """Images (chosen view) and labels for one cue strength and split, sorted by index."""
    records = [json.loads(line) for line in (Path(dataset) / "manifest.jsonl").read_text().splitlines()]
    records = sorted((r for r in records
                      if abs(r["cue_strength"] - cue_strength) < 1e-9 and r["split"] == split),
                     key=lambda r: r["index"])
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
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit-stream", type=int, help="smoke test: first N stream cups")
    parser.add_argument("--limit-test", type=int, help="smoke test: first N test cups")
    parser.add_argument("--save-dir", type=Path, help="save each seed's adapter and head here")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    stream_images, stream_y = load_split(args.dataset, args.cue_strength, args.view, "stream",
                                         args.limit_stream)
    test_images, test_y = load_split(args.dataset, args.cue_strength, args.view, "test",
                                     args.limit_test)
    manifest = Path(args.dataset) / "manifest.jsonl"
    result = {"student": "lora", "dataset": str(args.dataset), "cue_strength": args.cue_strength,
              "view": args.view, "stream": len(stream_y), "test": len(test_y),
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "teacher_splits": args.teacher_splits,
              "teacher_training_clips_allowed": args.allow_teacher_training_clips, "runs": []}
    for seed in args.seeds:
        config = config_from_args(args, seed, update_every=args.update_every,
                                  eval_every=args.eval_every)
        make_teacher = teacher_factory(args, seed)
        result["teacher_accuracy"] = make_teacher().accuracy()
        students = []

        def make_student():
            # Release the previous student (e.g. the matched-random reference) before loading.
            students.clear()
            gc.collect()
            students.append(LoraStudent(
                stream_images, test_images, model_id=args.model, device=args.device,
                local_files_only=args.local_files_only, rank=args.rank, lr=args.lr,
                head_lr=args.head_lr, steps_per_update=args.steps_per_update,
                batch_size=args.batch_size, seed=seed))
            students[-1].settings["view"] = args.view  # so saved artifacts record the view
            return students[-1]

        run = run_seed(make_student, make_teacher, stream_y, test_y, config,
                       matched_random=args.probe == "matched_random")
        if args.save_dir:
            students[-1].save(args.save_dir / f"seed{seed}")
        result["runs"].append(run)
        print(json.dumps({"seed": seed, **run["summary"]}), flush=True)
        students.clear()
        gc.collect()
    with open(args.out, "w") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
