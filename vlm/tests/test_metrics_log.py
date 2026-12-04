import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from knock2see_vlm.learning import Config, onehot, run_student
from knock2see_vlm.metrics_log import JsonlLog
from knock2see_vlm.predictor import MATERIALS

FOLLOW = Path(__file__).resolve().parents[1] / "scripts" / "wandb_follow.py"


def load_follow():
    spec = importlib.util.spec_from_file_location("wandb_follow", FOLLOW)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StubStudent:
    """Uniform on stream and test, perfect on val; fit reports two losses."""

    def predict_stream(self, i):
        return np.full(4, 0.25)

    def predict_test(self):
        return np.full((4, 4), 0.25)

    def predict_val(self):
        return np.eye(4) * 0.96 + 0.01

    def fit(self, indices, targets):
        return [1.0, 0.5]

    def state(self):
        return None


class LowConfidenceTeacher:
    """Right material, max probability 0.4 (below the old 0.5 threshold)."""

    def knock(self, material, exclude=()):
        return onehot(MATERIALS.index(material)) * 0.2 + 0.2, f"{material}{len(exclude)}"


class FakeRun:
    def __init__(self, log):
        self.log_rows, self.summary, self.finished = log, {}, False

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, row):
        self.log_rows.append(row)

    def finish(self):
        self.finished = True


class FakeWandb:
    def __init__(self):
        self.runs, self.rows = [], []

    def init(self, **kwargs):
        self.runs.append((kwargs, FakeRun(self.rows)))
        return self.runs[-1][1]


class MetricsLogTest(unittest.TestCase):
    def test_events_val_metrics_and_follower(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.jsonl"
            log = JsonlLog(path)
            run = run_student(StubStudent(), np.array([0, 1, 2, 3] * 2), np.arange(4),
                              LowConfidenceTeacher(),
                              Config(probe="always", update_every=4, eval_every=4, accept_conf=0.25),
                              val_y=np.arange(4), log=log.run("x_s0_always", group="x"))
            log.done()
            events = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([e["event"] for e in events],
                             ["start", "eval", "fit", "eval", "fit", "eval", "done"])
            self.assertEqual(events[2]["losses"], [1.0, 0.5])
            self.assertEqual(run["summary"]["pseudo_labels"], 8)  # 0.25 keeps every label
            self.assertEqual(run["summary"]["final_val_accuracy"], 1.0)
            self.assertEqual(run["summary"]["final_test_accuracy"], 0.25)
            self.assertEqual(run["curve"][1]["knocks_per_cup_block"], 1.0)

            fake = FakeWandb()
            follower = load_follow().Follower(path, "p", wandb=fake)
            self.assertEqual(follower.poll(), (7, True))
            self.assertEqual(len(fake.runs), 1)
            kwargs, wandb_run = fake.runs[0]
            self.assertEqual((kwargs["name"], kwargs["group"]), ("x_s0_always", "x"))
            self.assertTrue(wandb_run.finished)
            losses = [r["train/loss"] for r in fake.rows if "train/loss" in r]
            self.assertEqual(losses, [1.0, 0.5, 1.0, 0.5])
            evals = [r for r in fake.rows if "episode" in r]
            self.assertEqual([r["episode"] for r in evals], [0, 4, 8])
            self.assertEqual(evals[-1]["eval/val_accuracy"], 1.0)
            self.assertIn("eval/test_per_class_accuracy_ceramic", evals[-1])

            # A rerun appended after "done" is followed too; a replaced file starts over.
            log.run("x_s0_always", group="x")({"event": "eval", "episode": 0, "test_accuracy": 0.5})
            self.assertEqual(follower.poll(), (2, False))
            self.assertEqual(len(fake.runs), 2)
            path.write_text(json.dumps({"event": "done", "time": 0}) + "\n")
            self.assertEqual(follower.poll(), (1, True))
            self.assertTrue(fake.runs[1][1].finished)


if __name__ == "__main__":
    unittest.main()
