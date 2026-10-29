"""사후 보정: logit adjustment(LA)와 temperature scaling(TS). val_cal 배열만 받는다.

fit_* 함수는 val_cal의 logits·labels만 인자로 받으며 test 라벨을 받을 자리가 없다.
LA:  z'_c = z_c - tau * log(pi_c),  pi_c = n_c / sum(n),  tau in {0, 0.1, ..., 2.0}, val_cal Macro-F1 최대, 동점이면 작은 tau.
TS:  z' = z / T,  T in logspace(log10 .05, log10 20, 201) U {1}, val_cal NLL 최소, 동점이면 |log T| 작은 것, 그다음 작은 T.
"""
import math

import numpy as np

from v2.metrics import log_softmax, macro_f1

TAU_GRID = [round(0.1 * i, 1) for i in range(21)]


def temperature_grid():
    g = np.logspace(math.log10(0.05), math.log10(20.0), 201)
    return sorted(set([float(x) for x in g] + [1.0]))


def priors(counts):
    n = np.asarray(counts, dtype=np.float64)
    if np.any(n <= 0):
        raise ValueError("class counts must be positive")
    return n / n.sum()


def apply_la(logits, tau, counts):
    return np.asarray(logits, dtype=np.float64) - tau * np.log(priors(counts))[None, :]


def apply_ts(logits, T):
    if not T > 0:
        raise ValueError("temperature must be > 0")
    return np.asarray(logits, dtype=np.float64) / T


def _nll(z, y):
    return float(-log_softmax(z)[np.arange(len(y)), y].mean())


def fit_logit_adjustment(val_cal_logits, val_cal_labels, counts):
    y = np.asarray(val_cal_labels).astype(np.int64)
    scores = []
    for tau in TAU_GRID:
        pred = apply_la(val_cal_logits, tau, counts).argmax(1)
        scores.append(macro_f1(y, pred))
    best = max(scores)
    tau = min(t for t, s in zip(TAU_GRID, scores) if s == best)
    return dict(kind="logit_adjustment", tau=tau, grid=TAU_GRID, criterion="val_cal_macro_f1",
                criterion_value=best, priors=[float(p) for p in priors(counts)], class_counts=list(counts))


def fit_temperature(val_cal_logits, val_cal_labels):
    y = np.asarray(val_cal_labels).astype(np.int64)
    z = np.asarray(val_cal_logits, dtype=np.float64)
    grid = temperature_grid()
    vals = [(_nll(apply_ts(z, T), y), abs(math.log(T)), T) for T in grid]
    nll, _, T = min(vals)
    return dict(kind="temperature", T=T, grid_size=len(grid), criterion="val_cal_nll", criterion_value=nll)


def apply_fit(logits, fit):
    if fit is None:
        return np.asarray(logits, dtype=np.float64)
    if fit["kind"] == "logit_adjustment":
        return apply_la(logits, fit["tau"], fit["class_counts"])
    if fit["kind"] == "temperature":
        return apply_ts(logits, fit["T"])
    raise ValueError(f"unknown calibration {fit['kind']}")
