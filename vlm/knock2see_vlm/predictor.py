"""Conditional answer-sequence scoring, without generation or training."""
import json
import math

import numpy as np
from PIL import Image

MATERIALS = ("ceramic", "glass", "metal", "plastic")


def probabilities(values):
    if not isinstance(values, dict) or set(values) != set(MATERIALS):
        raise ValueError("Expected exactly four material probabilities")
    result = {m: float(values[m]) for m in MATERIALS}
    if (any(not math.isfinite(v) or not 0 <= v <= 1 for v in result.values())
            or not math.isclose(sum(result.values()), 1, abs_tol=1e-5)):
        raise ValueError("Invalid material probability vector")
    return result


def entropy(values):
    return -sum(p * math.log(p) for p in probabilities(values).values() if p > 0)


def build_prompt(audio_history=None, *, camera="robot0_eye_in_hand"):
    history = [probabilities(p) for p in (audio_history or [])]
    prompt = ("Identify the material of the cup in the RGB image. "
              "Answer with exactly one label: ceramic, glass, metal, or plastic. "
              "Do not include an explanation.")
    if camera == "robot0_eye_in_hand":
        prompt = ("You are seeing a bird's-eye view of the cup from the camera mounted "
                  "on the robot arm's wrist. " + prompt)
    if history:
        prompt += ("\nAcoustic classifier probabilities from successive distinct recordings "
                   "are listed below in chronological order. These are uncertain evidence, "
                   "not ground truth. The classifier can be wrong, and its errors can be "
                   "correlated across knocks. Reconsider the material using BOTH the image "
                   "and all acoustic observations; do not blindly copy the audio argmax.\n"
                   + json.dumps(history, allow_nan=False))
    return prompt


def answer_log_likelihood(logits, input_ids, answer_start):
    """Sum only answer tokens, shifted by one for causal next-token logits.

    Accepts either full-sequence logits or the last answer_length+1 logits.
    Includes the assistant end token supplied by the caller, excludes the prompt.
    """
    import torch
    length = input_ids.shape[1] - answer_start
    if answer_start < 1 or length < 1 or logits.shape[1] < length + 1:
        raise ValueError("Invalid answer boundary or insufficient scoring logits")
    selected = logits[:, -length - 1:-1, :].float().log_softmax(dim=-1)
    targets = input_ids[:, answer_start:].to(selected.device)
    return selected.gather(-1, targets.unsqueeze(-1)).sum().item()


class QwenMaterialPredictor:
    """One frozen model instance reused across predictions and episodes.

    Score label + <|im_end|> with sum log-likelihood (no length averaging).
    Four sequential forwards bound peak memory. No free-text probability parsing.
    """
    def __init__(self, model_id="Qwen/Qwen3-VL-2B-Instruct", *, device="auto",
                 temperature=1.0, local_files_only=False, camera="robot0_eye_in_hand",
                 answer_prefix=None):
        # answer_prefix (e.g. "Material:") starts the assistant turn; labels are then scored with
        # a leading space, which makes every label a single token. None keeps bare labels.
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.camera = camera
        self.answer_prefix = answer_prefix
        self.temperature = temperature
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, device_map=device, torch_dtype="auto",
            local_files_only=local_files_only)
        self.model.eval()
        self.model.requires_grad_(False)
        self.metadata = {"predictor": "qwen", "model_id": model_id,
                         "temperature": temperature,
                         "scoring": "sum_log_likelihood_label_plus_im_end",
                         "calibrated": False}

    def predict_proba(self, image, audio_history=None):
        import torch
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected H x W x 3 uint8 RGB")
            image = Image.fromarray(image)
        if not isinstance(image, Image.Image):
            raise ValueError("Expected RGB array or PIL image")
        image = image.convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": build_prompt(audio_history, camera=self.camera)}]}]
        prefix = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        answer_prefix = getattr(self, "answer_prefix", None)
        if answer_prefix:
            prefix += answer_prefix
        context = self.processor(text=[prefix], images=[image], return_tensors="pt")
        start = context["input_ids"].shape[1]
        scores = []
        with torch.inference_mode():
            for material in MATERIALS:
                answer = " " + material if answer_prefix else material
                inputs = self.processor(text=[prefix + answer + "<|im_end|>"],
                                        images=[image], return_tensors="pt")
                if not torch.equal(inputs["input_ids"][:, :start], context["input_ids"]):
                    raise ValueError("Tokenizer changed prompt boundary when appending answer")
                inputs = inputs.to(self.model.device)
                length = inputs["input_ids"].shape[1] - start
                output = self.model(**inputs, use_cache=False, logits_to_keep=length + 1)
                scores.append(answer_log_likelihood(output.logits, inputs["input_ids"], start))
                del output
        scores = np.asarray(scores, dtype=np.float64) / self.temperature
        if not np.isfinite(scores).all():
            raise ValueError("Model returned non-finite material scores")
        weights = np.exp(scores - scores.max())
        return dict(zip(MATERIALS, (weights / weights.sum()).tolist()))


class MockPredictor:
    """Explicit integration fixture, NOT a visual model or measured performance.

    Starts uniform and remains moderately uncertain after audio. Its fixed metal
    preference deliberately permits decisions that differ from audio argmax.
    """
    metadata = {"predictor": "MOCK", "real_inference": False, "calibrated": False}

    def predict_proba(self, image, audio_history=None):
        build_prompt(audio_history)  # Validate the same evidence contract.
        return dict(zip(MATERIALS, [.25] * 4 if not audio_history else [.15, .2, .45, .2]))
