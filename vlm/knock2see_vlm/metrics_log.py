"""Append-only JSONL of training events, for live curves.

Every line is one JSON object with ``time`` and ``event``: ``start`` (``run``, ``group``,
``config``), ``fit`` (``run``, ``episode``, ``buffer`` and the update's per-step ``losses``),
``eval`` (``run`` and one learning-curve point), ``end`` (``run`` and its ``summary``), and a
final ``done``. ``scripts/wandb_follow.py`` tails the file and streams it to wandb, so the
training itself needs neither wandb nor network access.
"""
import json
import time
from pathlib import Path


class JsonlLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record):
        line = json.dumps({"time": time.time(), **record})
        with self.path.open("a") as stream:
            stream.write(line + "\n")

    def run(self, name, group=None, config=None):
        """Start a run; returns a callable that logs records under that run name."""
        self.write({"event": "start", "run": name, "group": group, "config": config or {}})
        return lambda record: self.write({"run": name, **record})

    def done(self):
        self.write({"event": "done"})
