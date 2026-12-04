"""Stream a training's JSONL events (``lora.py --metrics``) to wandb while it runs.

Run it next to the training, on any machine that can reach wandb and read the file, e.g.
Windows reading a WSL run's file on a shared drive:

    python vlm/scripts/wandb_follow.py runs/x/metrics.jsonl --project knock2see

One wandb run per ``start`` line (``<name>_s<seed>_<phase>``, grouped by ``<name>``).
Curves: ``train/loss`` against ``train/step`` (every AdamW step, plus ``train/update_loss``,
the mean of each update), and ``eval/*`` against ``episode`` (cups seen so far):
``eval/val_accuracy`` is the convergence check, ``eval/test_accuracy`` the result. The byte
offset is kept in ``<file>.follow.json``, so a restarted follower continues the same wandb
runs. It exits on the ``done`` line, or after ``--idle`` seconds without a new line (a
missing file counts as idle); several files are followed one after another.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def flatten(record, prefix=""):
    """Numeric leaves of a nested dict as ``a_b`` keys (booleans as 0/1, others dropped).
    Nested names join with ``_``, not ``/``, so ``eval/*`` step definitions cover them."""
    out = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "_"))
        elif isinstance(value, bool):
            out[name] = int(value)
        elif isinstance(value, (int, float)):
            out[name] = value
    return out


class Follower:
    def __init__(self, path, project, entity=None, mode=None, tags=(), wandb=None):
        if wandb is None:
            import wandb
        self.wandb, self.path = wandb, Path(path)
        self.project, self.entity, self.mode, self.tags = project, entity, mode, list(tags)
        self.state_path = self.path.with_name(self.path.name + ".follow.json")
        self.offset, self.start, self.train_step, self.run = 0, None, 0, None
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            self.offset, self.start = state["offset"], state["start"]
            self.train_step = state["train_step"]
            if self.start is not None:
                self._open(self.start)  # resume the run that was open when we stopped

    def _save(self):
        self.state_path.write_text(json.dumps(
            {"offset": self.offset, "start": self.start, "train_step": self.train_step}))

    def _open(self, start):
        key = f"{self.path.resolve()}|{start['run']}|{start['time']}"
        self.run = self.wandb.init(
            project=self.project, entity=self.entity, mode=self.mode, name=start["run"],
            id=hashlib.sha1(key.encode()).hexdigest()[:16], resume="allow",
            group=start.get("group"), config=start.get("config") or {}, tags=self.tags,
            reinit="finish_previous")
        self.run.define_metric("train/step")
        self.run.define_metric("train/*", step_metric="train/step")
        self.run.define_metric("episode")
        self.run.define_metric("eval/*", step_metric="episode")
        self.start = start

    def _close(self, summary=None):
        if self.run is not None:
            if summary:
                self.run.summary.update(flatten(summary))
            self.run.finish()
        self.run, self.start = None, None

    def handle(self, record):
        """Apply one event; True once the training is done."""
        event = record.get("event")
        if event == "start":
            self._close()
            self.train_step = 0
            self._open(record)
        elif event == "fit" and self.run is not None:
            losses = record.get("losses") or []
            for k, loss in enumerate(losses):
                self.train_step += 1
                row = {"train/step": self.train_step, "train/loss": loss,
                       "train/episode": record["episode"], "train/buffer": record["buffer"]}
                if k == len(losses) - 1:
                    row["train/update_loss"] = sum(losses) / len(losses)
                self.run.log(row)
        elif event == "eval" and self.run is not None:
            metrics = {k: v for k, v in record.items() if k not in ("time", "run", "event", "episode")}
            self.run.log({"episode": record["episode"],
                          **{"eval/" + k: v for k, v in flatten(metrics).items()}})
        elif event == "end":
            self._close(record.get("summary"))
        elif event == "done":
            self._close()
            return True
        return False

    def poll(self):
        """Handle every complete new line; returns (lines handled, done). ``done`` only when
        the ``done`` line is the last thing in the file (a rerun may append after it)."""
        if self.path.stat().st_size < self.offset:  # file replaced or truncated: start over
            self._close()
            self.offset, self.train_step = 0, 0
            self._save()
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read()
        handled, done = 0, False
        while b"\n" in data:
            line, data = data.split(b"\n", 1)
            self.offset += len(line) + 1
            if line.strip():
                done = self.handle(json.loads(line))
                handled += 1
            self._save()  # after every line, so a restart never logs a row twice
        return handled, done and not data.strip()

    def follow(self, idle=3600.0, interval=5.0):
        last = time.time()
        while True:
            handled, done = self.poll() if self.path.exists() else (0, False)
            if done:
                return "done"
            if handled:
                last = time.time()
            elif time.time() - last > idle:
                self._close()
                return "idle"
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("metrics", type=Path, nargs="+",
                        help="one or more files, followed one after another")
    parser.add_argument("--project", default="knock2see")
    parser.add_argument("--entity")
    parser.add_argument("--mode", choices=("online", "offline"), help="default: wandb's own")
    parser.add_argument("--tags", nargs="*", default=[])
    parser.add_argument("--idle", type=float, default=3600.0,
                        help="exit after this many seconds without a new line")
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()
    for path in args.metrics:
        follower = Follower(path, args.project, args.entity, args.mode, args.tags)
        print(f"[wandb_follow] {path}: {follower.follow(args.idle, args.interval)}", flush=True)


if __name__ == "__main__":
    main()
