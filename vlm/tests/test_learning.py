import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:  # the learning head needs torch
    torch = None

from knock2see_vlm.dataset import check_request, jobs, merge
from knock2see_vlm.learning import (Config, FeatureStudent, Head, best_val_point, block_budgets, entropy,
                                    evaluate_probs, fuse, grouped_order, heads_disagree, matched_material_mask,
                                    matched_probe_mask, oracle, run_online, run_seed, run_student)
from knock2see_vlm.predictor import MATERIALS


def clusters(n_per_class, dim=16, separation=3.0, centre_seed=0, noise_seed=1):
    """Gaussian class clusters; the same centre_seed gives the same class centres."""
    centres = np.random.default_rng(centre_seed).normal(size=(4, dim)) * separation
    y = np.repeat(np.arange(4), n_per_class)
    return centres[y] + np.random.default_rng(noise_seed).normal(size=(len(y), dim)), y


class FakeTeacher:
    """Correct with probability `accuracy`, otherwise confidently wrong."""

    def __init__(self, accuracy=1.0, seed=0):
        self.accuracy, self.rng, self.calls = accuracy, np.random.default_rng(seed), 0

    def knock(self, material, exclude=()):
        self.calls += 1
        truth = MATERIALS.index(material)
        label = truth if self.rng.random() < self.accuracy else (truth + 1) % 4
        probs = np.full(4, 0.05)
        probs[label] = 0.85
        return probs, f"clip{self.calls}"


class MixedTeacher(FakeTeacher):
    """Every second recording is uninformative (uniform), so it fails acceptance."""

    def knock(self, material, exclude=()):
        probs, clip = super().knock(material, exclude)
        if self.calls % 2 == 0:
            probs[:] = 0.25
        return probs, clip


class ScriptedEnsemble:
    """Fixed per-cup head probabilities (heads x 4); test predictions stay uniform; fit only counts."""

    def __init__(self, members, n_test):
        self.members, self.n_test, self.fits = members, n_test, 0

    def predict_stream_members(self, i):
        return self.members[i]

    def predict_stream(self, i):
        return self.members[i].mean(0)

    def predict_test(self):
        return np.full((self.n_test, 4), 0.25)

    def fit(self, indices, targets):
        self.fits += 1

    def state(self):
        return {"fits": self.fits}


@unittest.skipIf(torch is None, "torch not installed")
class LearningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)  # many tiny L-BFGS fits: threads only add overhead
        cls.addClassCleanup(torch.set_num_threads, previous)

    def setUp(self):
        self.Xs, self.ys = clusters(60, noise_seed=1)  # stream
        self.Xt, self.yt = clusters(25, noise_seed=9)  # held-out test, same classes

    def test_head_uniform_before_fit_and_learns_soft_targets(self):
        head = Head(0.1)
        np.testing.assert_allclose(head.predict(self.Xs[:3]), 0.25)
        head.fit(self.Xs, np.eye(4)[self.ys] * 0.7 + 0.075)
        self.assertGreater((head.predict(self.Xt).argmax(1) == self.yt).mean(), 0.9)

    def test_uncertainty_probing_learns_and_knocks_less(self):
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                            Config(update_every=5, eval_every=40, seed=3))
        s = result["summary"]
        self.assertTrue(result["episodes"][0]["knocked"])  # untrained head is uniform
        self.assertGreater(s["final_test_accuracy"], 0.9)
        self.assertLess(s["knock_rate_last"], s["knock_rate_first"])
        self.assertEqual(set(s["final_test_per_class_accuracy"]), set(MATERIALS))
        self.assertEqual(result["curve"][0]["episode"], 0)
        self.assertEqual(result["curve"][-1]["episode"], len(self.ys))

    def test_soft_targets_keep_probing_at_low_tau_in_this_setting(self):
        # Behavioural check, not a bound: distilling 0.85/0.05/0.05/0.05 targets keeps the
        # head near the teacher's 0.59-nat entropy here, so tau = 0.5 keeps probing,
        # while hard targets let the head become more confident than the teacher.
        common = dict(tau=0.5, update_every=5, eval_every=240, seed=3)
        soft = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                          Config(labels="audio_soft", **common))
        hard = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                          Config(labels="audio_hard", **common))
        self.assertGreater(soft["summary"]["knock_rate_last"], 0.9)
        self.assertLess(hard["summary"]["knock_rate_last"], 0.5)

    def test_never_probe_never_learns(self):
        teacher = FakeTeacher()
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, teacher, Config(probe="never"))
        self.assertEqual(teacher.calls, 0)
        self.assertEqual(result["summary"]["pseudo_labels"], 0)
        self.assertAlmostEqual(result["summary"]["final_test_entropy"], math.log(4))

    def test_grouped_scenes_regroup_the_stream_and_reuse_labels(self):
        common = dict(update_every=5, eval_every=40, seed=3)
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                            Config(scene="grouped", scene_size=4, **common))
        episodes = result["episodes"]
        self.assertEqual(sorted(e["stream_index"] for e in episodes), list(range(len(self.ys))))
        scenes = {}
        for e in episodes:
            scenes.setdefault(e["scene"], []).append(e)
        positions = [e["scene"] for e in episodes]
        self.assertEqual(positions, sorted(positions))          # a scene's cups are consecutive
        for cups in scenes.values():
            self.assertEqual(len({int(self.ys[e["stream_index"]]) for e in cups}), 1)  # one material
            self.assertLessEqual(sum(e["knocked"] for e in cups), 1)  # every knock is accepted here
            for e in cups:
                self.assertFalse(e["knocked"] and e["reused"])
                if e["reused"]:
                    self.assertTrue(e["audio_correct"] and e["accepted"] and not e["clips"])
                    self.assertTrue(e["trained"] and e["label_correct"])
        s = result["summary"]
        self.assertEqual(s["scenes"], len(scenes))
        self.assertGreater(s["reused"], 0)
        self.assertEqual(s["reused_label_accuracy"], 1.0)
        self.assertEqual(s["pseudo_labels"], s["knocks"] + s["reused"])
        plain = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(), Config(**common))
        self.assertLess(s["knocks"], plain["summary"]["knocks"])
        self.assertNotIn("scene", plain["episodes"][0])           # default runs keep their layout

    def test_reused_labels_can_stay_out_of_training(self):
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                            Config(scene="grouped", train_on_reused=False, update_every=5, seed=3))
        s = result["summary"]
        self.assertGreater(s["reused"], 0)
        self.assertEqual(s["pseudo_labels"], s["knocks"])

    def test_frozen_student_never_fits(self):
        n = len(self.ys)
        frozen = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                            Config(freeze=True, update_every=5, eval_every=40, seed=3))
        s = frozen["summary"]
        self.assertAlmostEqual(s["final_test_entropy"], math.log(4))
        self.assertEqual(s["knocks"], n)                         # uniform vision is always uncertain
        self.assertEqual(s["pseudo_labels"], n)
        grouped = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                             Config(freeze=True, scene="grouped", update_every=5, eval_every=40, seed=3))
        g = grouped["summary"]
        self.assertEqual(g["knocks"], g["scenes"])                # one knock per scene, the rest reused
        self.assertEqual(g["reused"], n - g["scenes"])
        self.assertEqual(g["decided_by_sound_rate"], 1.0)

    def test_grouped_scenes_reject_matched_schedules(self):
        with self.assertRaises(ValueError):
            run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(), Config(scene="grouped"),
                       probe_mask=np.zeros(len(self.ys), dtype=bool))
        with self.assertRaises(ValueError):   # before any student or teacher is built
            run_seed(None, None, self.ys, self.yt, Config(scene="grouped"), matched_random=True)
        with self.assertRaises(ValueError):
            Config(scene="mixed")

    def test_disagreement_rule_knocks_only_when_heads_split(self):
        confident = np.tile([0.7, 0.1, 0.1, 0.1], (3, 1))
        split = np.array([[0.7, 0.1, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
        agreed_unsure = np.tile([0.4, 0.3, 0.2, 0.1], (3, 1))
        uniform = np.full((3, 4), 0.25)
        members = {0: confident, 1: split, 2: agreed_unsure, 3: uniform}
        labels = np.array([0, 1, 2, 3])

        def knocked(config):
            result = run_student(ScriptedEnsemble(members, 4), labels, labels, FakeTeacher(), config)
            return {e["stream_index"]: e["knocked"] for e in result["episodes"]}, result["episodes"]

        rule, episodes = knocked(Config(uncertainty="disagreement", update_every=10, eval_every=10))
        self.assertEqual(rule, {0: False, 1: True, 2: False, 3: True})
        self.assertEqual({e["stream_index"]: e["heads_disagree"] for e in episodes},
                         {0: False, 1: True, 2: False, 3: True})
        for e in episodes:   # p_v is the heads' mean
            self.assertAlmostEqual(e["entropy"], float(entropy(members[e["stream_index"]].mean(0))))
        plain, episodes = knocked(Config(tau=1.0, update_every=10, eval_every=10))
        self.assertEqual(plain, {0: False, 1: True, 2: True, 3: True})   # entropy of the mean
        self.assertNotIn("heads_disagree", episodes[0])

    def test_disagreement_rule_needs_an_ensemble(self):
        with self.assertRaises(ValueError):   # the feature student has no heads
            run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(), Config(uncertainty="disagreement"))
        with self.assertRaises(ValueError):
            heads_disagree(np.array([[0.7, 0.1, 0.1, 0.1]]))
        with self.assertRaises(ValueError):
            Config(uncertainty="margin")
        with self.assertRaises(ValueError):
            Config(scene="grouped", scene_size=1)

    def test_grouped_order_spreads_every_material_over_the_stream(self):
        for counts in ((60, 60, 60, 60), (100, 20, 20, 20)):
            y = np.repeat(np.arange(4), counts)
            order = np.random.default_rng(0).permutation(len(y))
            new, scene_ids = grouped_order(order, y, 4, np.random.default_rng(1))
            self.assertEqual(sorted(new.tolist()), list(range(len(y))))
            for s in range(scene_ids.max() + 1):
                self.assertEqual(len(set(y[new[scene_ids == s]].tolist())), 1)
            self.assertTrue((np.diff(scene_ids) >= 0).all())
            # every material shows up early (stratified), not only after a long run of one material
            early = y[new[: len(y) // 3]]
            self.assertEqual(set(early.tolist()), {0, 1, 2, 3})
            again, _ = grouped_order(order, y, 4, np.random.default_rng(1))
            np.testing.assert_array_equal(new, again)

    def test_reuse_only_replaces_knocks_of_uncertain_cups(self):
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                            Config(scene="grouped", update_every=5, eval_every=40, seed=3))
        episodes = result["episodes"]
        self.assertTrue(any(e["entropy"] < 0.8 for e in episodes))     # some cups are confident
        self.assertTrue(all(e["entropy"] >= 0.8 for e in episodes if e["reused"]))
        self.assertFalse(any(e["reused"] for e in episodes if e["entropy"] < 0.8))

    def test_rejected_knocks_create_no_reuse(self):
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, MixedTeacher(),
                            Config(scene="grouped", freeze=True, update_every=5, seed=3))
        last_accepted = {}
        for e in result["episodes"]:
            if e["knocked"] and e["accepted"]:
                last_accepted.setdefault(e["scene"], e["audio"])
            if e["reused"]:
                self.assertIn(e["scene"], last_accepted)                 # only after an accepted knock
                self.assertEqual(e["audio"], last_accepted[e["scene"]])  # the scene's first accepted label
        self.assertTrue(any(e["knocked"] and not e["accepted"] for e in result["episodes"]))

    def test_scene_reuse_off_keeps_the_order_only(self):
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                            Config(scene="grouped", scene_reuse=False, update_every=5, seed=3))
        self.assertEqual(result["summary"]["reused"], 0)
        self.assertIn("scene", result["episodes"][0])

    def test_best_val_point_is_the_first_maximum_after_the_start(self):
        curve = [{"episode": 0, "val_accuracy": 0.9}, {"episode": 10, "val_accuracy": 0.5},
                 {"episode": 20, "val_accuracy": 0.7}, {"episode": 30, "val_accuracy": 0.7}]
        self.assertEqual(best_val_point(curve)["episode"], 20)

    def test_on_checkpoint_sees_the_student_that_made_the_point(self):
        config = Config(update_every=5, eval_every=40, seed=3)
        student = FeatureStudent(self.Xs, self.Xt, config.l2)
        seen = []

        def on_checkpoint(point):
            now = evaluate_probs(student.predict_test(), self.yt, config.tau)["test_accuracy"]
            seen.append((point["episode"], point["test_accuracy"], now))

        result = run_student(student, self.ys, self.yt, FakeTeacher(), config, on_checkpoint=on_checkpoint)
        self.assertEqual([s[0] for s in seen], [p["episode"] for p in result["curve"]])
        self.assertTrue(all(recorded == now for _, recorded, now in seen))

    def test_label_controls_on_a_shared_schedule(self):
        common = dict(probe="always", update_every=10, eval_every=240, seed=0)
        gt = run_online(self.Xs, self.ys, self.Xt, self.yt, MixedTeacher(0.6), Config(labels="gt", **common))
        rand = run_online(self.Xs, self.ys, self.Xt, self.yt, MixedTeacher(0.6), Config(labels="random", **common))
        accepted = [e["accepted"] for e in gt["episodes"]]
        self.assertTrue(any(accepted) and not all(accepted))
        self.assertEqual(accepted, [e["accepted"] for e in rand["episodes"]])
        self.assertEqual([e["clips"] for e in gt["episodes"]], [e["clips"] for e in rand["episodes"]])
        self.assertEqual(gt["summary"]["final_pseudo_label_accuracy"], 1.0)
        self.assertGreater(gt["summary"]["final_test_accuracy"], rand["summary"]["final_test_accuracy"] + 0.3)

    def test_low_confidence_audio_is_rejected(self):
        result = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(),
                            Config(probe="always", accept_conf=0.9))
        self.assertEqual(result["summary"]["pseudo_labels"], 0)
        self.assertTrue(all(e["knocked"] and not e["accepted"] for e in result["episodes"]))

    def test_fusion_uses_audio_when_vision_is_uniform(self):
        idx = [0, 60, 120, 180]  # one cup of each material
        result = run_online(self.Xs[idx], self.ys[idx], self.Xt, self.yt, FakeTeacher(1.0),
                            Config(probe="always", update_every=100))
        self.assertTrue(all(e["sort_correct"] for e in result["episodes"]))
        self.assertFalse(all(e["vision_correct"] for e in result["episodes"]))

    def test_fuse_handles_zero_overlap(self):
        fused = fuse(np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0, 0]))
        self.assertTrue(np.isfinite(fused).all())
        self.assertAlmostEqual(fused.sum(), 1.0)

    def test_final_partial_batch_is_fitted(self):
        # 7 episodes with update_every=5: fits happen at 5 and, for the remainder, at 7.
        idx = [0, 60, 120, 180, 1, 61, 121]
        sizes, original_fit = [], Head.fit

        def tracked_fit(head, X, T):
            sizes.append(len(X))
            return original_fit(head, X, T)

        with patch.object(Head, "fit", tracked_fit):
            result = run_online(self.Xs[idx], self.ys[idx], self.Xt, self.yt, FakeTeacher(1.0),
                                Config(probe="always", update_every=5, eval_every=100))
        self.assertEqual(sizes, [5, 7])
        self.assertEqual(len(result["head_state"]["W"]), self.Xs.shape[1])

    def test_extreme_sharpening_stays_finite(self):
        result = run_online(self.Xs[:20], self.ys[:20], self.Xt, self.yt, FakeTeacher(),
                            Config(probe="always", labels="audio_soft", target_temperature=1e-4))
        self.assertTrue(np.isfinite(result["summary"]["final_test_nll"]))

    def test_malformed_inputs_are_rejected(self):
        bad_y = self.ys.copy()
        bad_y[0] = -1
        nan_X = self.Xs.copy()
        nan_X[0, 0] = np.nan
        for args in ((self.Xs[:0], self.ys[:0], self.Xt, self.yt),
                     (self.Xs, bad_y, self.Xt, self.yt),
                     (nan_X, self.ys, self.Xt, self.yt),
                     (self.Xs, self.ys, self.Xt[:, :3], self.yt)):
            with self.assertRaises(ValueError):
                run_online(*args, FakeTeacher(), Config())
        with self.assertRaises(ValueError):  # too few examples per class for the folds
            oracle(self.Xs[[0, 60, 120, 180]], self.ys[[0, 60, 120, 180]], self.Xt, self.yt)

    def test_matched_errors_spends_block_budgets_on_wrong_predictions(self):
        reference = np.random.default_rng(0).random(95) < 0.3
        budget = block_budgets(reference, 20)
        teacher = FakeTeacher()
        result = run_online(self.Xs[:95], self.ys[:95], self.Xt, self.yt, teacher,
                            Config(probe="matched_errors", update_every=5), probe_budget=budget)
        self.assertEqual(teacher.calls, int(reference.sum()))
        for k, start in enumerate(range(0, 95, 20)):
            block = result["episodes"][start:start + 20]
            self.assertEqual(sum(e["knocked"] for e in block), budget[k])
            left = budget[k]
            for j, e in enumerate(block):
                if e["knocked"] and e["vision_correct"]:
                    self.assertLessEqual(len(block) - j, left)  # forced to use the budget
                if not e["knocked"] and not e["vision_correct"]:
                    self.assertEqual(left, 0)  # wrong cups are skipped only without budget
                left -= int(e["knocked"])
        with self.assertRaises(ValueError):
            run_online(self.Xs[:95], self.ys[:95], self.Xt, self.yt, FakeTeacher(),
                       Config(probe="matched_errors"))

    def test_matched_random_mask_preserves_block_budgets(self):
        rng = np.random.default_rng(0)
        reference = rng.random(95) < 0.3
        mask = matched_probe_mask(reference, 20, np.random.default_rng(1))
        for start in range(0, 95, 20):
            self.assertEqual(mask[start:start + 20].sum(), reference[start:start + 20].sum())
        teacher = FakeTeacher()
        result = run_online(self.Xs[:95], self.ys[:95], self.Xt, self.yt, teacher,
                            Config(probe="random"), probe_mask=mask)
        self.assertEqual(result["summary"]["probes"], int(reference.sum()))
        self.assertEqual(teacher.calls, int(reference.sum()))

    def test_matched_material_mask_preserves_block_and_material_counts(self):
        rng = np.random.default_rng(3)
        stream_y = rng.integers(0, 4, 95)
        order = rng.permutation(95)
        knocked = rng.random(95) < 0.3
        reference = [{"stream_index": int(i), "knocked": bool(k)} for i, k in zip(order, knocked)]
        mask = matched_material_mask(reference, stream_y, 20, np.random.default_rng(1))
        material = stream_y[order]
        for start in range(0, 95, 20):
            for k in range(4):
                here = material[start:start + 20] == k
                self.assertEqual((mask[start:start + 20] & here).sum(),
                                 (knocked[start:start + 20] & here).sum())
        self.assertFalse(np.array_equal(mask, knocked))   # same counts, other cups
        again = matched_material_mask(reference, stream_y, 20, np.random.default_rng(1))
        np.testing.assert_array_equal(mask, again)

    def test_matched_material_runs_reference_block_random_and_material_random(self):
        phases = []
        run = run_seed(lambda: FeatureStudent(self.Xs, self.Xt, 0.1), FakeTeacher, self.ys, self.yt,
                       Config(tau=0.5, update_every=5, eval_every=20), matched_material=True,
                       log_factory=lambda phase: phases.append(phase))
        self.assertEqual(phases, ["uncertainty", "matched_random", "matched_material"])
        reference = run["matched_to"]
        self.assertEqual(len(reference["episodes"]), len(self.ys))
        ref_order = [e["stream_index"] for e in reference["episodes"]]
        for other in (run, run["block_random"]):
            self.assertEqual([e["stream_index"] for e in other["episodes"]], ref_order)
            self.assertEqual(other["summary"]["probes"], reference["summary"]["probes"])
        per_material = lambda r: np.bincount([self.ys[e["stream_index"]] for e in r["episodes"]
                                              if e["knocked"]], minlength=4).tolist()
        self.assertEqual(per_material(run), per_material(reference))
        self.assertEqual(run["probe_schedule"]["kind"], "matched_material")
        self.assertEqual(run["block_random"]["probe_schedule"]["kind"], "matched_random")
        with self.assertRaises(ValueError):
            run_seed(None, None, self.ys, self.yt, Config(), matched_random=True,
                     matched_material=True)

    def test_seed_is_deterministic(self):
        a = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(0.8, 1), Config(seed=5))
        b = run_online(self.Xs, self.ys, self.Xt, self.yt, FakeTeacher(0.8, 1), Config(seed=5))
        self.assertEqual(a["summary"], b["summary"])

    def test_oracle_selects_l2_by_stream_cv_and_reports_curve(self):
        result = oracle(self.Xs, self.ys, self.Xt, self.yt, l2_grid=(0.1, 10.0), folds=3, sizes=(8, 32))
        self.assertIn(result["l2"], (0.1, 10.0))
        self.assertEqual(result["best_cv_accuracy"], result["cv_accuracy"][str(result["l2"])])
        self.assertGreater(result["test"]["test_accuracy"], 0.9)
        self.assertEqual([c["labels"] for c in result["learning_curve"]], [8, 32])
        # Test labels never influence the selected l2.
        shuffled = oracle(self.Xs, self.ys, self.Xt, self.yt[::-1].copy(), l2_grid=(0.1, 10.0),
                          folds=3, sizes=())
        self.assertEqual(shuffled["l2"], result["l2"])

    def test_config_validation(self):
        for bad in (dict(tau=2.0), dict(labels="oracle"), dict(accept_conf=1.5),
                    dict(l2=-1.0), dict(target_temperature=0.0)):
            with self.assertRaises(ValueError):
                Config(**bad)

    def test_entropy_range(self):
        self.assertAlmostEqual(float(entropy([0.25] * 4)), math.log(4))
        self.assertAlmostEqual(float(entropy([1, 0, 0, 0])), 0.0, places=6)


class DatasetTest(unittest.TestCase):
    def test_request_validation(self):
        with self.assertRaises(ValueError):
            check_request([0.251, 0.254], {"stream": 1, "test": 1})
        with self.assertRaises(ValueError):
            check_request([1.5], {"stream": 1, "test": 1})
        with self.assertRaises(ValueError):
            check_request([0.5], {"stream": 0, "test": 1})
        with self.assertRaises(ValueError):
            check_request([0.5], {"stream": 1, "test": 1, "val": -1})
        val_jobs = [j for j in jobs([0.5], {"stream": 1, "test": 1, "val": 2}) if j[1] == "val"]
        self.assertEqual(len(val_jobs), 8)

    def test_merge_rejects_incomplete_and_accepts_complete(self):
        per_material = {"stream": 1, "test": 1}
        with tempfile.TemporaryDirectory() as out:
            def write(cue, split, index, size=256, artifacts=True):
                folder = Path(out) / f"cs_{cue:.2f}" / split / f"cup_{index:04d}"
                folder.mkdir(parents=True, exist_ok=True)
                if artifacts:
                    (folder / "rgb.png").write_bytes(b"png")
                    (folder / "cup.xml").write_text("<mujoco/>")
                (folder / "record.json").write_text(json.dumps(
                    {"cue_strength": cue, "split": split, "index": index, "camera": "wrist",
                     "size": size, "image": str(folder / "rgb.png"), "xml": str(folder / "cup.xml")}))
            expected = jobs([0.5], per_material)
            for job in expected[:-1]:
                write(*job)
            with self.assertRaises(ValueError):  # one record missing
                merge(out, [0.5], per_material)
            write(*expected[-1], size=128)
            with self.assertRaises(ValueError):  # mixed render settings
                merge(out, [0.5], per_material)
            write(*expected[-1])
            (Path(out) / "cs_0.50/test/cup_0000/rgb.png").unlink()
            with self.assertRaises(ValueError):  # record without its image
                merge(out, [0.5], per_material)
            write(*expected[-1 - 3])  # recreate cup_0000 of the test split
            self.assertEqual(len(merge(out, [0.5], per_material)), len(expected))
            self.assertTrue((Path(out) / "manifest.jsonl").exists())


class HeldOutTeacherTest(unittest.TestCase):
    def test_rejects_training_clips_unless_ablation(self):
        from knock2see_vlm.teacher import HeldOutTeacher
        for splits in (("train",), ("valid", "train"), ()):
            with self.assertRaises(ValueError):
                HeldOutTeacher(splits)
        with self.assertRaises(ValueError):
            HeldOutTeacher(("train", "bogus"), allow_training_clips=True)
        try:
            teacher = HeldOutTeacher(("train", "valid", "test"), allow_training_clips=True)
        except (ImportError, FileNotFoundError) as exc:
            self.skipTest(f"simulator or audio data unavailable: {exc}")
        self.assertEqual({len(teacher.pools[m][0]) for m in MATERIALS}, {2000})

    def test_only_held_out_splits_and_no_repeats(self):
        try:
            from knock2see_vlm.teacher import HeldOutTeacher
            teacher = HeldOutTeacher(seed=0)
        except (ImportError, FileNotFoundError) as exc:
            self.skipTest(f"simulator or audio data unavailable: {exc}")
        from knock2see_sim.audio_feedback import AudioFeedback
        splits = {c["audio_id"]: c["split"] for pool in AudioFeedback().pools.values() for c in pool}
        for material in MATERIALS:
            ids, probs = teacher.pools[material]
            self.assertEqual(len(ids), 200)
            self.assertEqual({splits[i] for i in ids}, {"test"})
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
        used = set()
        for _ in range(20):
            _, clip = teacher.knock("glass", exclude=used)
            self.assertNotIn(clip, used)
            used.add(clip)
        self.assertTrue(all(0 <= v <= 1 for v in teacher.accuracy().values()))


if __name__ == "__main__":
    unittest.main()
