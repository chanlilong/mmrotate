# Copyright (c) OpenMMLab. All rights reserved.
"""Rules that turn dataset statistics and simulated assignments into suggestions.

Every rule returns the suggested value and a one-line reason, so the report
can say why. The evidence behind each rule is in ``README.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

TIE = 0.01  # probe-score differences below this are ties (assigner_tuning/README.md)


def nwd_constant(sizes: Sequence[float]) -> tuple[float, str]:
    """NWD ``C`` = the mean object size ``sqrt(w * h)`` (NWD paper, Xu et al. 2022)."""
    c = float(sum(sizes) / max(1, len(sizes)))
    return round(c, 1), f'mean GT size sqrt(w*h) = {c:.1f} px (NWD paper rule)'


def test_caps(max_gts: int, nms_pre: int, max_per_img: int) -> tuple[dict, str]:
    """``test_cfg`` caps above the densest image, or a dense image is cut off at test time."""
    need = int(math.ceil(1.2 * max_gts / 100.0)) * 100
    out = dict(max_per_img=max(max_per_img, need), nms_pre=max(nms_pre, 10 * need))
    ok = max_per_img >= need and nms_pre >= 10 * need
    why = f'densest image has {max_gts} GTs; ' + (
        'config caps are fine' if ok else f'raise max_per_img to {out["max_per_img"]}'
    )
    return out, why


def neg_thr(curve: dict[float, float], max_ignored: float) -> tuple[float, str]:
    """Smallest ``neg_thr`` whose ignore band is at most ``max_ignored`` priors per GT.

    ``curve`` maps ``neg_thr`` to ignored priors per GT. Everything that is not a
    positive and not below ``neg_thr`` gets no loss; on AI-TOD v2 removing the
    band (1.01) gained +1.7 mAP over the paper's 0.3 (A4 -> A7).
    """
    if max_ignored <= 0:
        # Only a threshold above every possible NWD guarantees no ignored prior
        # on every image; the curve is an average.
        thr = 1.01
    else:
        ok = sorted(t for t, v in curve.items() if v <= max_ignored + 1e-9)
        thr = ok[0] if ok else max(curve)
    return thr, (
        'ignored priors/GT: '
        + ', '.join(f'{t:g}: {v:.1f}' for t, v in sorted(curve.items()))
        + (
            '; no ignore band wanted: 1.01 makes every non-positive a negative'
            if max_ignored <= 0
            else f'; smallest with <= {max_ignored:g} ignored/GT'
        )
    )


def count_knob(starved: dict[int, float], current: int, tol: float = 0.005) -> tuple[int, str]:
    """Positives-per-GT knob (DSL ``topk``, RKA ``topk``, ``rka_topk``): never below ``current``.

    The probe score favours fewer, better positives, so it cannot lower a count
    knob: on AI-TOD v2 the score-picked DSL ``topk`` 5 (default 13) lost 0.5 mAP
    and ``rka_topk`` 1 (default 3) lost 0.9. A larger value is taken only when
    it lowers starvation in the focus bin by more than ``tol``; then the
    smallest such value at the knee.
    """
    detail = ', '.join(f'{v:g}: {100 * s:.1f}' for v, s in sorted(starved.items()))
    up = {v: s for v, s in starved.items() if v >= current}
    low = min(up.values())
    if starved[current] - low <= tol:
        return current, (
            f'starved % in focus bin: {detail}; keep {current:g}: fewer positives score '
            'higher but train worse, and no larger value starves fewer objects'
        )
    pick = min(v for v, s in up.items() if s <= low + tol)
    return pick, (
        f'starved % in focus bin: {detail}; raise to {pick:g}, the smallest value '
        f'within {100 * tol:.1f} pts of the lowest starvation (never lowered on score)'
    )


def best_by_score(
    scores: dict[object, float],
    starved: dict[object, float],
    current: object,
    cap: float,
    tie: float = TIE,
    starve_tol: float = 0.005,
) -> tuple[object, str]:
    """Highest score among values within the starvation cap; keep ``current`` on a tie.

    If no value meets the cap, every value within ``starve_tol`` of the lowest
    starvation competes instead: a 0.1-point starvation difference must not
    override a clearly better score.
    """
    allowed = [v for v in scores if starved[v] <= cap]
    note = ''
    if not allowed:
        low = min(starved.values())
        allowed = [v for v in scores if starved[v] <= low + starve_tol]
        note = (
            f' (all over the cap: values within {100 * starve_tol:.1f} pts of the lowest compete)'
        )
    best = max(allowed, key=lambda v: scores[v])
    if current in allowed and scores[best] - scores[current] < tie:
        best = current
        verdict = 'tie: keep'
    else:
        verdict = 'best'
    detail = ', '.join(
        f'{v}: {scores[v]:.3f}' + ('' if v in allowed else ' (excluded)') for v in scores
    )
    return best, f'score {detail}{note}; {verdict} {best}'


def candidate_topk(same: dict[int, float], target: float = 0.995) -> tuple[int, str]:
    """Smallest ``candidate_topk`` matching like the exact dense solve for ``target`` of GTs."""
    ok = sorted(k for k, s in same.items() if s >= target)
    k = ok[0] if ok else max(same)
    return k, (
        'same prior as the dense optimum: '
        + ', '.join(f'{k_}: {100 * s:.1f}%' for k_, s in sorted(same.items()))
        + f'; smallest >= {100 * target:.1f}%'
    )


def match_times(nms_free: bool, scores: dict[int, float]) -> tuple[int, str]:
    """1 keeps the detector NMS-free; otherwise the best-scoring value."""
    detail = ', '.join(f'{k}: {v:.3f}' for k, v in sorted(scores.items()))
    if nms_free or not scores:
        return 1, f'one-to-one keeps inference NMS-free (score {detail})'
    best = max(scores, key=lambda k: scores[k])
    return best, f'score {detail}; best {best} (needs NMS when > 1)'
