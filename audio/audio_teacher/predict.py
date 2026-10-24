"""Run the audio teacher on one WAV file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audio_teacher import AudioTeacher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict the material in a single impact-sound WAV file."
    )
    parser.add_argument("wav_file", type=Path, help="WAV file to classify")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/my_matcha_project.pt"),
        help="trained checkpoint (default: artifacts/my_matcha_project.pt)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device, such as cpu or cuda (default: cpu)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.wav_file.is_file():
        parser.error(f"WAV file does not exist: {args.wav_file}")
    if args.wav_file.suffix.lower() != ".wav":
        parser.error(f"input must be a .wav file: {args.wav_file}")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")

    teacher = AudioTeacher.from_checkpoint(args.checkpoint, device=args.device)
    prediction = teacher.predict(args.wav_file)

    result = {
        "input": str(args.wav_file),
        "checkpoint": str(args.checkpoint),
        "label": prediction.label,
        "confidence": prediction.confidence,
        "probabilities": prediction.probabilities,
        "entropy": prediction.entropy,
        "normalized_entropy": prediction.normalized_entropy,
        "margin": prediction.margin,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
