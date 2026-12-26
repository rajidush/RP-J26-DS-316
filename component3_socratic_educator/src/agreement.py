"""
Agreement between independent raters on the items they both rated (spec story 48):
percent agreement, prevalence (so a high agreement on a rare value is visible),
Krippendorff's alpha for nominal labels and ordinal scores, and Gwet's AC1 for pass/fail items,
whose rare failures make kappa low or undefined despite high agreement. A
missing rating (a skip) is None and never counts as a judgement. For the classifier comparison (ticket 19,
analysis plan sections 5-6): Cohen's kappa, the Wilson interval on a proportion, and a seeded percentile
bootstrap interval.

Krippendorff, K. (2011). Computing Krippendorff's Alpha-Reliability. Annenberg
School for Communication, University of Pennsylvania.
Gwet, K. L. (2008). Computing inter-rater reliability and its variance in the
presence of high agreement. British Journal of Mathematical and Statistical
Psychology, 61(1), 29-48.
Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and
Psychological Measurement, 20(1), 37-46.
Newcombe, R. G. (1998). Two-sided confidence intervals for the single proportion:
comparison of seven methods. Statistics in Medicine, 17(8), 857-872.
Efron, B., & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Callable, Hashable, Optional, Sequence

Value = Optional[Hashable]


def percent_agreement(pairs: Sequence[tuple[Value, Value]]) -> Optional[float]:
    """The share of pairs with the same value, over pairs where neither rating is missing."""
    rated = [(a, b) for a, b in pairs if a is not None and b is not None]
    return sum(a == b for a, b in rated) / len(rated) if rated else None


def prevalence(pairs: Sequence[tuple[Value, Value]]) -> dict:
    """Each value's share of all ratings in pairs where neither rating is missing."""
    values = Counter(v for a, b in pairs if a is not None and b is not None for v in (a, b))
    total = sum(values.values())
    return {v: n / total for v, n in sorted(values.items(), key=lambda kv: str(kv[0]))}


def _coincidences(units: Sequence[Sequence[Value]]) -> tuple[Counter, Counter, float]:
    """Krippendorff's coincidence matrix o_ck over the pairable units (two or more ratings),
    each value's total n_c, and n, the number of pairable values."""
    coincidence: Counter = Counter()
    for unit in units:
        rated = [v for v in unit if v is not None]
        if len(rated) < 2:
            continue
        for i, a in enumerate(rated):
            for j, b in enumerate(rated):
                if i != j:
                    coincidence[a, b] += 1 / (len(rated) - 1)
    totals: Counter = Counter()
    for (a, _), weight in coincidence.items():
        totals[a] += weight
    return coincidence, totals, sum(coincidence.values())


def krippendorff_alpha_nominal(units: Sequence[Sequence[Value]]) -> Optional[float]:
    """Alpha over units (one list of ratings per item, any number of raters, None = missing).
    Only units with two or more ratings are pairable. None when nothing is pairable or every
    rating has one value, since then disagreement expected by chance is zero."""
    coincidence, totals, n = _coincidences(units)
    if n <= 1:
        return None
    expected = (n * n - sum(t * t for t in totals.values())) / (n * (n - 1))
    if expected == 0:
        return None
    observed = sum(w for (a, b), w in coincidence.items() if a != b) / n
    return 1 - observed / expected


def gwet_ac1(pairs: Sequence[tuple[Value, Value]], categories: Sequence[Hashable]) -> Optional[float]:
    """AC1 for two raters over the pairs where neither rating is missing, on the item's q possible
    categories (Gwet 2008): chance agreement is the sum of pi_k(1 - pi_k) over q - 1, where pi_k is
    category k's share of both raters' ratings. None when no pair is rated."""
    rated = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not rated:
        return None
    observed = sum(a == b for a, b in rated) / len(rated)
    shares = Counter(v for pair in rated for v in pair)
    expected = sum(shares[k] / (2 * len(rated)) * (1 - shares[k] / (2 * len(rated))) for k in categories)
    expected /= len(categories) - 1
    return (observed - expected) / (1 - expected)


def krippendorff_alpha_ordinal(units: Sequence[Sequence[Value]], order: Sequence[Hashable]) -> Optional[float]:
    """Alpha with the ordinal metric, for scores such as 0/1/2 whose values are ranked by `order`:
    the distance between c and k grows with how many pairable values lie between them,
    delta^2 = (sum of n_g for g from c to k - (n_c + n_k) / 2)^2 (Krippendorff 2011).
    None when nothing is pairable or every rating has one value."""
    coincidence, totals, n = _coincidences(units)
    if n <= 1:
        return None
    rank = {v: i for i, v in enumerate(order)}

    def delta2(c, k):
        low, high = sorted((rank[c], rank[k]))
        return (sum(totals[g] for g in order[low:high + 1]) - (totals[c] + totals[k]) / 2) ** 2

    expected = sum(totals[c] * totals[k] * delta2(c, k) for c in totals for k in totals)
    if expected == 0:
        return None
    observed = sum(weight * delta2(c, k) for (c, k), weight in coincidence.items())
    return 1 - (n - 1) * observed / expected


def cohen_kappa(pairs: Sequence[tuple[Value, Value]]) -> Optional[float]:
    """Cohen's kappa for two sources (Cohen 1960) over the pairs where neither is missing: observed agreement
    corrected by the agreement expected from each source's own marginal shares. None when no pair is rated or
    chance agreement is total (both sources gave one and the same value)."""
    rated = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not rated:
        return None
    observed = sum(a == b for a, b in rated) / len(rated)
    first, second = Counter(a for a, _ in rated), Counter(b for _, b in rated)
    expected = sum(first[v] * second[v] for v in first) / (len(rated) ** 2)
    return None if expected == 1 else (observed - expected) / (1 - expected)


BOOTSTRAP_RESAMPLES = 1000   # analysis plan section 5
BOOTSTRAP_SEED = 20261127


def bootstrap_interval(units: Sequence, statistic: Callable[[Sequence], Optional[float]],
                       resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                       level: float = 0.95) -> Optional[dict]:
    """A percentile bootstrap interval over units (Efron & Tibshirani 1993): the statistic on `resamples` draws of
    len(units) units with replacement, from a seeded generator. A draw where the statistic is undefined (None, such
    as alpha when every rating has one value) is left out, and `resamples` reports how many counted. None when none
    did."""
    rng = random.Random(seed)
    values = sorted(v for v in (statistic(rng.choices(units, k=len(units))) for _ in range(resamples))
                    if v is not None)
    if not values:
        return None
    m = len(values)
    return {"low": values[math.floor(m * (1 - level) / 2)], "high": values[math.ceil(m * (1 + level) / 2) - 1],
            "resamples": m, "seed": seed, "level": level}


Z_95 = 1.959963984540054   # the standard normal's 97.5th percentile


def wilson_interval(successes: int, n: int) -> Optional[tuple[float, float]]:
    """The Wilson score interval for a proportion (Newcombe 1998, method 3), which stays inside 0-1 and
    behaves at 0 and n, unlike the normal approximation. None when n is 0."""
    if n == 0:
        return None
    p, z = successes / n, Z_95
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denominator = 1 + z * z / n
    return max(0.0, (centre - margin) / denominator), min(1.0, (centre + margin) / denominator)
