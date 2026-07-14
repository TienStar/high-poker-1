"""Feature views for high-poker-1 (published; train == serve exactly).

tree_view: per-chunk behavioral aggregates + bucket/entropy fingerprints from
           the base library, plus chunk-size descriptors (raw and log) so the
           model learns the group-size axis (live groups are larger than
           benchmark groups), plus this miner's DISPERSION lens.
wide_view: tree_view merged with the v2 order-statistic aggregates into one
           deduplicated dictionary (the neural member consumes this union).

Dispersion lens (high-poker-1 only): the base library reports each behavioral
metric as a fixed stat panel (min/q10/q50/q90/max/mean/std). Those are level
descriptors; a scripted actor is separated less by where a metric sits than by
how tightly it concentrates. For every metric exposing q10/q50/q90 this view
adds two scale-free shape terms:

  __disp = (q90 - q10) / |q50|   relative spread, scale-free so it survives the
                                 benchmark(30-40) -> live(80-105) size shift;
  __skew = (q90 + q10 - 2*q50) / (q90 - q10)   quantile skew in [-1, 1].

Both are ratios of quantiles the trees would otherwise have to reconstruct
through many splits, and both are bounded, so the neural member consumes them
without scale blowup.
"""
import math

from features_v2 import extract_features_v2
from poker44_ml.features import chunk_features

_EPS = 1e-6
_CLIP = 1e6
_STATS = ("min", "q10", "q25", "q50", "q75", "q90", "max", "mean", "std")


def _finite(x):
    """Clip to a finite range: mat() fills NaN but NOT inf, and an inf would
    poison StandardScaler -> PCA -> MLP for the whole batch."""
    if x != x or x == float("inf") or x == float("-inf"):
        return 0.0
    return max(-_CLIP, min(_CLIP, float(x)))


def _stat_panels(d):
    """Group `{metric}_{stat}` keys back into {metric: {stat: value}}."""
    panels = {}
    for key, value in d.items():
        for stat in _STATS:
            suffix = "_" + stat
            if key.endswith(suffix):
                panels.setdefault(key[: -len(suffix)], {})[stat] = value
                break
    return panels


def _dispersion_terms(d):
    out = {}
    for metric, panel in _stat_panels(d).items():
        q10, q50, q90 = panel.get("q10"), panel.get("q50"), panel.get("q90")
        if q10 is None or q50 is None or q90 is None:
            continue
        spread = q90 - q10
        out[metric + "__disp"] = _finite(spread / (abs(q50) + _EPS))
        out[metric + "__skew"] = _finite((q90 + q10 - 2.0 * q50) / (abs(spread) + _EPS))
    return out


def tree_view(chunk):
    hands = chunk or []
    d = chunk_features(hands)
    n = float(len(hands))
    d["hand_count"] = n
    d["hand_count_log"] = math.log1p(n)
    d.update(_dispersion_terms(d))
    return d


def wide_view(chunk):
    d = dict(extract_features_v2(chunk or []))
    d.update(tree_view(chunk))
    return d
