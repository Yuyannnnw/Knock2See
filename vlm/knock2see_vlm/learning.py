"""Online cross-modal learning: knock when vision is uncertain, learn vision from audio.

The visual student is a softmax-regression head on frozen Qwen3-VL features
(``features.py``). Each episode presents one new cup from the training stream:

1. predict p_v from the cup's image; uncertainty U = entropy(p_v) in nats;
2. probe (KNOCK) if the policy says so: ``uncertainty`` (U >= tau, as in ``policy.py``),
   ``random`` (probability q), ``always`` or ``never``; or follow an explicit probe mask
   (used for the matched-budget random control); or, as an oracle upper bound for any probe
   rule, spend a paired run's per-block budget on cups the student currently gets wrong
   (``matched_errors``; ground truth picks the cups, the labels stay audio);
3. a knock draws distinct held-out recordings of the cup's material (``teacher.py``);
   their mean teacher probabilities p_a become a training target when max(p_a) >= accept_conf;
4. sort by argmax of p_v, or of the normalized product p_v * p_a after a knock (a heuristic,
   not a calibrated posterior; rejected low-confidence audio still informs this sort);
5. every ``update_every`` episodes, and at the end, refit the head on all accepted targets.

Targets: ``audio_hard`` (argmax of p_a; default), ``audio_soft`` (p_a, optionally sharpened
by ``target_temperature`` < 1), ``gt`` (true material, upper bound), ``random``. Training on
soft targets drives the head toward the teacher's own confidence, so with tau below the
teacher's typical entropy probing need not stop. Accepted examples are shared across target
conditions only when the probe schedule and audio draws are shared: for H1 comparisons use
``probe="always"``. Reduced knocking alone is not success: a confidently wrong head also
stops probing, so report per-class accuracy and confident errors too.
Held-out test cups are evaluated vision-only (KNOCK disabled). Ground truth is used only to
choose the audio pool (the struck material), for evaluation and for the ``gt`` control.
"""
import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .predictor import MATERIALS

PROBES = ("uncertainty", "random", "always", "never")
LABELS = ("audio_hard", "audio_soft", "gt", "random")
CONFIDENT = 0.8  # probability above which a wrong prediction counts as a confident error


def entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return -(p * np.log(p)).sum(-1)


def onehot(index, n=len(MATERIALS)):
    target = np.zeros(n)
    target[index] = 1.0
    return target


def fuse(p_v, p_a):
    """Normalized product of vision and audio probabilities, computed in log space."""
    log = np.log(np.maximum(p_v, 1e-300))
    if p_a is not None:
        log = log + np.log(np.maximum(p_a, 1e-300))
    fused = np.exp(log - log.max())
    return fused / fused.sum()


class Head:
    """Softmax regression on standardized features; uniform until the first fit."""

    def __init__(self, l2=0.1):
        self.l2, self.params = l2, None

    def fit(self, X, T):
        import torch
        X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
        T = torch.as_tensor(np.asarray(T), dtype=torch.float64)
        mean, std = X.mean(0), X.std(0, unbiased=False).clamp_min(1e-6)
        Z = (X - mean) / std
        W = torch.zeros(Z.shape[1], T.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(T.shape[1], dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([W, b], lr=1, max_iter=200, history_size=20,
                                      line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = (-(T * torch.log_softmax(Z @ W + b, dim=1)).sum(1).mean()
                    + 0.5 * self.l2 * (W ** 2).sum())
            loss.backward()
            return loss

        optimizer.step(closure)
        self.params = tuple(t.detach().numpy() for t in (mean, std, W, b))
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.params is None:
            return np.full((len(X), len(MATERIALS)), 1.0 / len(MATERIALS))
        mean, std, W, b = self.params
        logits = ((X - mean) / std) @ W + b
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(1, keepdims=True)


@dataclass
class Config:
    probe: str = "uncertainty"
    tau: float = 0.8               # nats; ln 4 = 1.386 is the maximum
    knock_prob: float = 0.5        # for probe="random"
    knocks_per_probe: int = 1
    accept_conf: float = 0.5       # minimum max(p_a) to keep a training target
    labels: str = "audio_hard"
    target_temperature: float = 1.0  # < 1 sharpens audio_soft targets (ablation)
    l2: float = 0.1
    update_every: int = 10
    eval_every: int = 20
    seed: int = 0

    def __post_init__(self):
        if self.probe not in PROBES + ("matched_errors",) or self.labels not in LABELS:
            raise ValueError("unknown probe or label source")
        if not 0 <= self.tau <= math.log(4) or not 0 <= self.knock_prob <= 1:
            raise ValueError("tau must be in [0, ln 4] and knock_prob in [0, 1]")
        if not 0 <= self.accept_conf <= 1:
            raise ValueError("accept_conf must be in [0, 1]")
        if not math.isfinite(self.l2) or self.l2 < 0:
            raise ValueError("l2 must be finite and nonnegative")
        if not math.isfinite(self.target_temperature) or self.target_temperature <= 0:
            raise ValueError("target_temperature must be finite and positive")
        if self.knocks_per_probe < 1 or self.update_every < 1 or self.eval_every < 1:
            raise ValueError("counts must be positive")


def teacher_seed(seed):
    """Teacher RNG seed, independent of the order/probe/label streams of the same run."""
    return int(np.random.SeedSequence([seed, 3]).generate_state(1)[0])


def evaluate(head, X, y, tau):
    return evaluate_probs(head.predict(X), y, tau)


def evaluate_probs(P, y, tau):
    """Vision-only metrics of class probabilities P (n x 4) against labels y."""
    P, y = np.asarray(P, dtype=np.float64), np.asarray(y)
    H = entropy(P)
    predicted, confidence = P.argmax(1), P.max(1)
    return {"test_accuracy": float((predicted == y).mean()),
            "test_per_class_accuracy": {m: float((predicted[y == k] == k).mean())
                                        for k, m in enumerate(MATERIALS) if (y == k).any()},
            "test_confident_error": float(((predicted != y) & (confidence >= CONFIDENT)).mean()),
            "test_entropy": float(H.mean()),
            "test_would_knock": float((H >= tau).mean()),
            "test_nll": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())}


def matched_probe_mask(reference_knocked, block, rng):
    """Random probe schedule with the reference run's probe count in every block."""
    reference = np.asarray(reference_knocked, dtype=bool)
    mask = np.zeros(len(reference), dtype=bool)
    for start in range(0, len(reference), block):
        stop = min(start + block, len(reference))
        count = int(reference[start:stop].sum())
        mask[start + rng.choice(stop - start, size=count, replace=False)] = True
    return mask


def block_budgets(reference_knocked, block):
    """Probe count of the reference run in every block of ``block`` episodes."""
    reference = np.asarray(reference_knocked, dtype=bool)
    return [int(reference[start:start + block].sum()) for start in range(0, len(reference), block)]


class FeatureStudent:
    """The frozen-feature student: a ``Head`` refit from scratch on the whole buffer."""

    def __init__(self, stream_X, test_X, l2):
        self.stream_X, self.test_X, self.head = stream_X, test_X, Head(l2)

    def predict_stream(self, i):
        return self.head.predict(self.stream_X[i])[0]

    def predict_test(self):
        return self.head.predict(self.test_X)

    def fit(self, indices, targets):
        self.head.fit(self.stream_X[np.asarray(indices)], targets)

    def state(self):
        if self.head.params is None:
            return None
        return {k: v.tolist() for k, v in zip(("mean", "std", "W", "b"), self.head.params)}


def check_labels(*label_sets):
    for y in label_sets:
        y = np.asarray(y)
        if (y.ndim != 1 or len(y) == 0 or not np.issubdtype(y.dtype, np.integer)
                or not ((0 <= y) & (y < len(MATERIALS))).all()):
            raise ValueError("Expected nonempty 1-D integer class labels")


def run_online(stream_X, stream_y, test_X, test_y, teacher, config, probe_mask=None,
               probe_budget=None):
    """Online loop with the frozen-feature student; see ``run_student``."""
    stream_X, stream_y = np.asarray(stream_X), np.asarray(stream_y)
    test_X, test_y = np.asarray(test_X), np.asarray(test_y)
    for X, y in ((stream_X, stream_y), (test_X, test_y)):
        if (X.ndim != 2 or X.shape[1] == 0 or y.shape != (len(X),) or len(y) == 0
                or not np.isfinite(X).all() or not np.issubdtype(y.dtype, np.integer)
                or not ((0 <= y) & (y < len(MATERIALS))).all()):
            raise ValueError("Expected nonempty finite features and aligned integer class labels")
    if np.shape(stream_X)[1] != np.shape(test_X)[1]:
        raise ValueError("Stream and test feature dimensions differ")
    return run_student(FeatureStudent(stream_X, test_X, config.l2), stream_y, test_y,
                       teacher, config, probe_mask, probe_budget)


def run_student(student, stream_y, test_y, teacher, config, probe_mask=None, probe_budget=None,
                val_y=None, log=None):
    """One pass over the stream in a seeded random order; returns curve, episodes, summary.

    ``student`` provides ``predict_stream(i)`` (4 probabilities for stream item i),
    ``predict_test()`` (n_test x 4), ``fit(stream_indices, targets)`` and ``state()``;
    it must predict uniformly before its first fit. ``probe_budget`` (with
    ``config.probe == "matched_errors"``) gives the probe count of every ``eval_every`` block;
    a cup is knocked while budget is left if its current vision prediction is wrong, or if the
    block's remaining cups no longer exceed its remaining budget.
    With ``val_y`` the student must also provide ``predict_val()``; every checkpoint then adds
    ``val_*`` metrics (held-out cups for watching convergence; ``test_*`` stays the result).
    ``log`` (optional callable) receives every fit (``fit`` may return its per-step losses)
    and every checkpoint as a dict, e.g. a ``metrics_log.JsonlLog`` run for live wandb curves.
    """
    stream_y, test_y = np.asarray(stream_y), np.asarray(test_y)
    check_labels(stream_y, test_y)
    if val_y is not None:
        val_y = np.asarray(val_y)
        check_labels(val_y)
    rng_order, rng_probe, rng_label = (np.random.default_rng([config.seed, k]) for k in range(3))
    order = rng_order.permutation(len(stream_y))
    if probe_mask is not None and len(probe_mask) != len(order):
        raise ValueError("probe_mask must have one entry per stream episode")
    if (config.probe == "matched_errors") != (probe_budget is not None):
        raise ValueError("probe_budget goes with probe='matched_errors' and only with it")
    if probe_budget is not None:
        if probe_mask is not None or len(probe_budget) != -(-len(order) // config.eval_every):
            raise ValueError("probe_budget needs one count per eval block and no probe_mask")
        budget_left = [int(b) for b in probe_budget]
    buffer_idx, buffer_T, buffer_ok = [], [], []
    episodes, curve, knocks, fitted = [], [], 0, 0

    def checkpoint(t):
        previous = curve[-1] if curve else {"episode": 0, "knocks": 0}
        point = {"episode": t, "knocks": knocks, "buffer": len(buffer_idx),
                 "knocks_per_cup_block": ((knocks - previous["knocks"]) / (t - previous["episode"])
                                          if t > previous["episode"] else None),
                 "pseudo_label_accuracy": float(np.mean(buffer_ok)) if buffer_ok else None,
                 **evaluate_probs(student.predict_test(), test_y, config.tau)}
        if val_y is not None:
            point.update({"val_" + k[len("test_"):]: v for k, v in
                          evaluate_probs(student.predict_val(), val_y, config.tau).items()})
        curve.append(point)
        if log is not None:
            log({"event": "eval", **point})

    checkpoint(0)
    for t, i in enumerate(order, 1):
        truth = int(stream_y[i])
        p_v = np.asarray(student.predict_stream(int(i)), dtype=np.float64)
        u = float(entropy(p_v))
        if probe_budget is not None:
            b = (t - 1) // config.eval_every
            cups_left = min((b + 1) * config.eval_every, len(order)) - t + 1
            knock = budget_left[b] > 0 and (int(p_v.argmax()) != truth or cups_left <= budget_left[b])
            budget_left[b] -= int(knock)
        elif probe_mask is not None:
            knock = bool(probe_mask[t - 1])
        elif config.probe == "uncertainty":
            knock = u >= config.tau
        elif config.probe == "random":
            knock = bool(rng_probe.random() < config.knock_prob)
        else:
            knock = config.probe == "always"
        p_a, accepted, clips = None, False, []
        if knock:
            draws = []
            for _ in range(config.knocks_per_probe):
                probs, clip = teacher.knock(MATERIALS[truth], exclude=set(clips))
                clips.append(clip)
                draws.append(probs)
            knocks += len(draws)
            p_a = np.mean(draws, axis=0)
            accepted = bool(p_a.max() >= config.accept_conf)
            if accepted:
                if config.labels == "audio_hard":
                    target = onehot(int(p_a.argmax()))
                elif config.labels == "audio_soft":
                    log_target = np.log(np.maximum(p_a, 1e-12))
                    target = np.exp((log_target - log_target.max()) / config.target_temperature)
                    target = target / target.sum()
                elif config.labels == "gt":
                    target = onehot(truth)
                else:
                    target = onehot(int(rng_label.integers(len(MATERIALS))))
                buffer_idx.append(int(i))
                buffer_T.append(target)
                buffer_ok.append(int(target.argmax()) == truth)
        fused = fuse(p_v, p_a)
        episodes.append({"episode": t, "stream_index": int(i), "entropy": u, "knocked": bool(knock),
                         "clips": clips, "audio": None if p_a is None else p_a.round(6).tolist(),
                         "accepted": accepted,
                         "vision_correct": int(p_v.argmax()) == truth,
                         "audio_correct": None if p_a is None else int(p_a.argmax()) == truth,
                         "sort_correct": int(fused.argmax()) == truth})
        if (t % config.update_every == 0 or t == len(order)) and len(buffer_idx) > fitted:
            losses = student.fit(buffer_idx, buffer_T)
            fitted = len(buffer_idx)
            if log is not None:
                log({"event": "fit", "episode": t, "buffer": fitted,
                     "losses": None if losses is None else [float(x) for x in losses]})
        if t % config.eval_every == 0 or t == len(order):
            checkpoint(t)
    window = min(100, len(episodes) // 2) or len(episodes)

    def rate(key, part):
        return float(np.mean([e[key] for e in part]))

    summary = {"episodes": len(episodes), "probes": int(sum(e["knocked"] for e in episodes)),
               "knocks": knocks, "pseudo_labels": len(buffer_idx), "window": window,
               "knock_rate_first": rate("knocked", episodes[:window]),
               "knock_rate_last": rate("knocked", episodes[-window:]),
               "sort_accuracy": rate("sort_correct", episodes),
               "sort_accuracy_last": rate("sort_correct", episodes[-window:]),
               **{"final_" + k: v for k, v in curve[-1].items()
                  if k.startswith(("test_", "val_")) or k == "pseudo_label_accuracy"}}
    return {"config": asdict(config), "summary": summary, "curve": curve, "episodes": episodes,
            "head_state": student.state()}


def run_seed(make_student, make_teacher, stream_y, test_y, config, matched_random=False,
             matched_errors=False, val_y=None, log_factory=None):
    """Run one seed. With ``matched_random`` or ``matched_errors``, run uncertainty probing
    first, then a fresh student and teacher with the same probe count per ``eval_every``
    block: at random positions (``matched_random``) or on the cups the new student currently
    gets wrong (``matched_errors``, an oracle upper bound for any probe rule).
    ``make_student()`` and ``make_teacher()`` build fresh instances. ``log_factory(phase)``
    returns a ``log`` callable (or None) for each student run; ``phase`` names its probe rule."""
    if matched_random and matched_errors:
        raise ValueError("choose matched_random or matched_errors, not both")
    if matched_random or matched_errors:
        config = Config(**{**asdict(config), "probe": "uncertainty"})
    def logged(phase, **kwargs):
        log = log_factory(phase) if log_factory else None
        result = run_student(make_student(), stream_y, test_y, make_teacher(), val_y=val_y,
                             log=log, **kwargs)
        if log is not None:
            log({"event": "end", "summary": result["summary"]})
        return result

    run = logged(config.probe, config=config)
    reference = run
    if matched_random:
        mask = matched_probe_mask([e["knocked"] for e in run["episodes"]], config.eval_every,
                                  np.random.default_rng([config.seed, 4]))
        run = logged("matched_random", config=Config(**{**asdict(config), "probe": "random"}),
                     probe_mask=mask)
        run["probe_schedule"] = {"kind": "matched_random", "block": config.eval_every,
                                 "mask": mask.tolist()}
    if matched_errors:
        budget = block_budgets([e["knocked"] for e in run["episodes"]], config.eval_every)
        run = logged("matched_errors",
                     config=Config(**{**asdict(config), "probe": "matched_errors"}),
                     probe_budget=budget)
        run["probe_schedule"] = {"kind": "matched_errors", "block": config.eval_every,
                                 "budget": budget}
    if run is not reference:
        run["matched_to"] = {k: reference[k] for k in ("config", "curve", "summary")}
    return run


def add_online_arguments(parser):
    """Probe/target/schedule/teacher options shared by the feature and LoRA CLIs."""
    parser.add_argument("--probe", choices=PROBES + ("matched_random", "matched_errors"),
                        default="uncertainty",
                        help="matched_random: random probes with a paired uncertainty run's "
                             "probe count in every eval block; matched_errors: the same counts "
                             "spent on cups the student currently gets wrong (oracle bound)")
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--knock-prob", type=float, default=0.5)
    parser.add_argument("--knocks-per-probe", type=int, default=1)
    parser.add_argument("--accept-conf", type=float, default=0.5)
    parser.add_argument("--labels", choices=LABELS, default="audio_hard")
    parser.add_argument("--target-temperature", type=float, default=1.0)
    parser.add_argument("--teacher-splits", nargs="+", default=["test"],
                        help="RealImpact splits to draw knocks from (default: test objects only)")
    parser.add_argument("--allow-teacher-training-clips", action="store_true",
                        help="ablation only: let --teacher-splits include train")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))


def config_from_args(args, seed, **overrides):
    probe = "uncertainty" if args.probe in ("matched_random", "matched_errors") else args.probe
    return Config(**{"probe": probe, "tau": args.tau, "knock_prob": args.knock_prob,
                     "knocks_per_probe": args.knocks_per_probe, "accept_conf": args.accept_conf,
                     "labels": args.labels, "target_temperature": args.target_temperature,
                     "seed": seed, **overrides})


def teacher_factory(args, seed):
    from .teacher import HeldOutTeacher
    return lambda: HeldOutTeacher(args.teacher_splits, seed=teacher_seed(seed),
                                  allow_training_clips=args.allow_teacher_training_clips)


def stratified_folds(y, folds, rng):
    fold = np.empty(len(y), dtype=int)
    for k in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == k))
        fold[members] = np.arange(len(members)) % folds
    return fold


def oracle(stream_X, stream_y, test_X, test_y, l2_grid=(0.01, 0.1, 1.0, 10.0), folds=5,
           sizes=(8, 16, 32, 64, 128, 256), seed=0):
    """Supervised upper bound with true labels.

    l2 is chosen by stratified cross-validation on the stream only; ``cv_accuracy`` is the
    number to use for choosing difficulty levels and feature views (the test set must not
    be used for those choices). The learning curve fits nested random prefixes with the l2
    chosen on the full stream, so its label counts exclude the labels used to pick l2.
    """
    counts = np.bincount(stream_y, minlength=len(MATERIALS))
    if type(folds) is not int or folds < 2 or counts.min() < folds:
        raise ValueError("Need at least `folds` stream examples of every material")
    rng = np.random.default_rng(seed)
    fold = stratified_folds(stream_y, folds, rng)
    labels = np.eye(len(MATERIALS))
    cv = {}
    for l2 in l2_grid:
        scores = []
        for f in range(folds):
            fit, held = fold != f, fold == f
            head = Head(l2).fit(stream_X[fit], labels[stream_y[fit]])
            scores.append(float((head.predict(stream_X[held]).argmax(1) == stream_y[held]).mean()))
        cv[l2] = float(np.mean(scores))
    best = max(l2_grid, key=lambda l2: (cv[l2], -l2))
    full = evaluate(Head(best).fit(stream_X, labels[stream_y]), test_X, test_y, math.log(4))
    order = rng.permutation(len(stream_y))
    curve = []
    for n in sizes:
        if n < len(stream_y):
            idx = order[:n]
            curve.append({"labels": n, **evaluate(Head(best).fit(stream_X[idx], labels[stream_y[idx]]),
                                                   test_X, test_y, math.log(4))})
    return {"cv_accuracy": {str(k): v for k, v in cv.items()}, "best_cv_accuracy": cv[best],
            "l2": best, "test": full, "learning_curve": curve}


def load(features, cue_strength, feature):
    data = np.load(features)
    rows = np.isclose(data["cue_strength"], cue_strength)
    if not rows.any():
        raise ValueError(f"No records with cue strength {cue_strength}")
    split = data["split"][rows]
    X, y = data[feature][rows], data["label"][rows].astype(int)
    zero_shot = data["zero_shot"][rows]
    stream, test = split == "stream", split == "test"
    if not stream.any() or not test.any():
        raise ValueError("Need nonempty stream and test splits")
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError("Features must be a finite nonempty-width 2-D matrix")
    return X[stream], y[stream], X[test], y[test], zero_shot[test]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", required=True)
    parser.add_argument("--cue-strength", type=float, required=True)
    parser.add_argument("--feature", default="crop_last",
                        help="full_last, full_image, crop_last or crop_image")
    parser.add_argument("--mode", choices=("online", "oracle", "zero_shot"), default="online")
    add_online_arguments(parser)
    parser.add_argument("--l2", type=float, default=0.1)
    parser.add_argument("--update-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    stream_X, stream_y, test_X, test_y, zero_shot = load(args.features, args.cue_strength, args.feature)
    result = {"features": args.features, "cue_strength": args.cue_strength, "feature": args.feature,
              "mode": args.mode, "stream": len(stream_y), "test": len(test_y),
              "features_sha256": hashlib.sha256(Path(args.features).read_bytes()).hexdigest()}
    with np.load(args.features) as saved:
        if "provenance" in saved:
            result["feature_provenance"] = json.loads(saved["provenance"].item())
    if args.mode == "zero_shot":
        H = entropy(zero_shot)
        result["zero_shot"] = {"test_accuracy": float((zero_shot.argmax(1) == test_y).mean()),
                               "test_entropy": float(H.mean())}
    elif args.mode == "oracle":
        result["oracle"] = oracle(stream_X, stream_y, test_X, test_y, seed=args.seeds[0])
    else:
        result["teacher_splits"] = args.teacher_splits
        result["teacher_training_clips_allowed"] = args.allow_teacher_training_clips
        result["runs"] = []
        for seed in args.seeds:
            config = config_from_args(args, seed, l2=args.l2, update_every=args.update_every,
                                      eval_every=args.eval_every)
            make_teacher = teacher_factory(args, seed)
            result["teacher_accuracy"] = make_teacher().accuracy()
            result["runs"].append(run_seed(
                lambda: FeatureStudent(stream_X, test_X, config.l2), make_teacher,
                stream_y, test_y, config, matched_random=args.probe == "matched_random",
                matched_errors=args.probe == "matched_errors"))
    with open(args.out, "w") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
    printable = {k: v for k, v in result.items() if k != "runs"}
    if "runs" in result:
        printable["summaries"] = [r["summary"] for r in result["runs"]]
    print(json.dumps(printable, indent=1))


if __name__ == "__main__":
    main()
