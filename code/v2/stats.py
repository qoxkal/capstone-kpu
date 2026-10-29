"""쌍 비교 통계. 입력은 이미 짝지은 차이 벡터 d = candidate - control (같은 seed끼리, 0~1 단위).

- 평균·SD·부트스트랩 95% CI: 차이 벡터의 pair index를 재표본 (두 모델을 따로 재표본하지 않음).
- 주 p-value: 단측 paired t. 우월성 H1: mu>0, 비열등성 H1: mu>-delta (d+delta에 대한 단측 t).
  seed 수가 작은 모형 기반 근사다.
- 비열등성 '네 지표 모두' 주장은 intersection-union: 지표별 p의 최댓값이 주장 p.
- Holm: 가족 안의 주장 p를 단조 보정. 하나라도 미완료면 가족을 줄이지 않고 pending.
- Wilcoxon 부호순위는 민감도 분석으로만 보고한다.
- 퇴화 입력: n<2 -> insufficient_n, 차이가 모두 0 -> 효과 0·p=1, 0이 아닌 상수 -> degenerate_zero_variance (자동 통과 없음).
"""
import math

import numpy as np


def bootstrap_ci(d, resamples, seed, level=0.95):
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    idx = rng.integers(0, len(d), size=(resamples, len(d)))
    means = d[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def one_sided_t(x):
    """H1: mean(x) > 0. 반환 (p, status)."""
    from scipy import stats
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2:
        return None, "insufficient_n"
    sd = float(x.std(ddof=1))
    if np.all(x == 0):
        return 1.0, "zero_difference"
    if sd <= 1e-12 * max(1.0, float(np.abs(x).max())):  # 부동소수점 오차 수준의 분산 = 상수 차이
        return None, "degenerate_zero_variance"
    t = float(x.mean() / (sd / math.sqrt(n)))
    return float(stats.t.sf(t, n - 1)), "ok"


def wilcoxon_greater(x):
    from scipy import stats
    x = np.asarray(x, dtype=np.float64)
    nz = int(np.count_nonzero(x))
    if nz == 0:
        return dict(p=None, status="all_zero", n_nonzero=0, zero_method="wilcox")
    res = stats.wilcoxon(x, alternative="greater", zero_method="wilcox")
    return dict(p=float(res.pvalue), status="ok", n_nonzero=nz, zero_method="wilcox (zeros dropped)")


def metric_stats(d, kind, margin, resamples, seed, level=0.95):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    out = dict(n=n, mean=float(d.mean()) if n else None, sd=float(d.std(ddof=1)) if n > 1 else None,
               deltas=[float(v) for v in d])
    if n >= 2:
        out["ci_low"], out["ci_high"] = bootstrap_ci(d, resamples, seed, level)
    else:
        out["ci_low"] = out["ci_high"] = None
    shift = margin if kind == "noninferiority" else 0.0
    out["margin"] = margin if kind == "noninferiority" else None
    out["p"], out["p_status"] = one_sided_t(d + shift)
    out["wilcoxon"] = wilcoxon_greater(d + shift) if n >= 1 else None
    return out


def holm(pvals):
    """pvals: {id: p or None}. None이 하나라도 있으면 전부 None(pending)으로 돌려준다."""
    if any(p is None for p in pvals.values()):
        return {k: None for k in pvals}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def decide(kind, metrics, adj_p, alpha, margins):
    if adj_p is None:
        return "pending"
    if kind == "superiority":
        (name, s), = metrics.items()
        return "pass" if adj_p < alpha and s["mean"] > 0 else "not_shown"
    ok = all(s["mean"] > -margins[k] and s["ci_low"] is not None and s["ci_low"] > -margins[k] for k, s in metrics.items())
    return "pass" if adj_p < alpha and ok else "not_shown"


def claim_p(kind, metrics):
    ps = [s["p"] for s in metrics.values()]
    if any(p is None for p in ps):
        return None
    return max(ps) if kind == "noninferiority" else ps[0]


def mcnemar_exact(cand_correct, ctrl_correct):
    from scipy import stats
    a = np.asarray(cand_correct, dtype=bool)
    b_ = np.asarray(ctrl_correct, dtype=bool)
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    if b + c == 0:
        return dict(b=0, c=0, p=1.0, status="no_discordant_pairs")
    return dict(b=b, c=c, p=float(stats.binomtest(b, b + c, 0.5).pvalue), status="ok")
