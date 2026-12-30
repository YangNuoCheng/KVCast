"""Question-row attention proxy and calibrated quantities (Section V-A).

The proxy replaces the unknown answer-step attention with the question-row
attention of a full-precision forward pass. The three scalar calibration
constants and the per-layer sensitivity tables are fixed offline and stay
unchanged during scheduling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import (
    BANDWIDTH_HZ,
    HEAD_DIM,
    KV_HEADS,
    LAYERS,
    PARAM_BITS,
    reception_probability_with_overhead,
)


def _default_key_sensitivity():
    return np.array(
        [
            (1.28419, 0.572892),
            (0.393406, 0.223667),
            (0.496296, 0.427946),
            (0.469556, 0.36819),
            (0.393238, 0.543532),
            (0.476674, 0.451541),
            (0.458942, 0.49928),
            (0.382866, 0.413937),
            (0.522017, 0.457338),
            (0.456188, 0.410373),
            (0.490344, 0.37218),
            (0.406184, 0.460372),
            (0.493742, 0.428217),
            (0.493653, 0.361555),
            (0.680406, 0.563287),
            (0.49537, 0.747837),
            (0.580601, 0.41389),
            (0.546575, 0.552411),
            (0.359411, 0.503328),
            (0.764922, 0.685937),
            (0.522263, 0.567598),
            (0.468431, 0.458076),
            (0.485873, 0.46383),
            (0.598902, 0.487356),
            (0.501996, 0.574592),
            (0.392883, 0.727975),
            (0.592846, 0.506497),
            (0.472568, 0.34354),
        ],
        dtype=float,
    )


def _default_value_sensitivity():
    return np.array(
        [
            (3.32651, 3.24782),
            (3.24305, 3.24068),
            (3.23934, 3.24399),
            (3.24633, 3.2404),
            (3.25694, 3.24409),
            (3.2147, 3.22728),
            (3.23985, 3.24157),
            (3.19501, 3.24246),
            (3.22609, 3.24441),
            (3.28502, 3.19858),
            (3.22717, 3.27772),
            (3.22719, 3.27213),
            (3.20762, 3.23704),
            (3.22731, 3.22233),
            (3.23528, 3.27697),
            (3.21348, 3.22771),
            (3.24293, 3.22691),
            (3.27481, 3.23523),
            (3.22637, 3.20468),
            (3.23454, 3.23227),
            (3.23485, 3.23683),
            (3.27532, 3.25267),
            (3.23799, 3.24049),
            (3.18917, 3.23979),
            (3.28469, 3.23422),
            (3.22713, 3.26139),
            (3.20815, 3.23707),
            (3.24307, 3.23736),
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class Calibration:
    """Offline-fitted proxy constants.

    Defaults are the three scalar constants reported in the paper and the
    per-(layer, KV head) key and value sensitivities fitted on four held-out
    calibration passages. A custom calibration can supply tensors of any
    consistent shape ``(layers, kv_heads)``.
    """

    theta_e: float = 22.52
    theta_q: float = 2.27e-3
    theta_m: float = 0.669
    key_sensitivity: np.ndarray = field(default_factory=_default_key_sensitivity)
    value_sensitivity: np.ndarray = field(default_factory=_default_value_sensitivity)

    def __post_init__(self):
        if self.theta_e <= 0 or self.theta_q <= 0 or self.theta_m <= 0:
            raise ValueError("calibration constants must be positive")
        key = np.asarray(self.key_sensitivity, dtype=float)
        value = np.asarray(self.value_sensitivity, dtype=float)
        if key.shape != value.shape or key.ndim != 2:
            raise ValueError("sensitivity tables must share a (layers, kv_heads) shape")
        object.__setattr__(self, "key_sensitivity", key)
        object.__setattr__(self, "value_sensitivity", value)


DEFAULT_CALIBRATION = Calibration()


def pair_deviation(question_query, keys, question_weights, pairs):
    r"""Question-row deviation of every adjacent candidate pair, Eq. (26).

    For user :math:`u` and pair :math:`t` with cluster :math:`\mathcal C`,

    .. math::
        \chi_{u,t}=\sum_{l,h}\frac{w_{\mathcal C}}{|\mathcal C|\sqrt d}
        \sum_{j\in\mathcal C}\left|q^\top(\bar k_{\mathcal C}-k_j)\right|.

    Arguments
    ---------
    question_query:
        Score-domain question-row query :math:`W_Q\mathrm{LN}(h)/\sqrt d`,
        shape ``(users, layers, kv_heads, head_dim)`` or
        ``(layers, kv_heads, head_dim)``. The ``1/sqrt(d)`` factor is already
        included, so the remaining contraction is a plain dot product.
    keys:
        Full-precision keys before merging, shape
        ``(layers, kv_heads, positions, head_dim)``.
    question_weights:
        Full-precision question-row attention weights, shape
        ``(users, layers, kv_heads, positions)``. Weights on positions the
        user does not retrieve are zero.
    pairs:
        Integer array of shape ``(num_pairs, 2)`` holding the two positions
        of every pair, in the order used by the scheduler.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(users, num_pairs)`` with nonnegative deviations.
    """
    keys = np.asarray(keys, dtype=float)
    weights = np.asarray(question_weights, dtype=float)
    query = np.asarray(question_query, dtype=float)
    if query.ndim == 3:
        query = np.broadcast_to(query[None], (weights.shape[0],) + query.shape)
    pairs = np.asarray(pairs, dtype=int)
    if keys.ndim != 4 or weights.ndim != 4 or query.ndim != 4:
        raise ValueError("keys, weights and query must have layer and head axes")
    if (
        query.shape[1] != keys.shape[0]
        or query.shape[2] != keys.shape[1]
        or query.shape[3] != keys.shape[3]
        or weights.shape[1:] != keys.shape[:3]
    ):
        raise ValueError("layer/head shapes of query, keys and weights disagree")
    if query.shape[0] != weights.shape[0]:
        raise ValueError("query and weight user axes disagree")
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must have shape (num_pairs, 2)")
    if pairs.size and (pairs.min() < 0 or pairs.max() >= keys.shape[2]):
        raise IndexError("pair position outside the key array")
    if pairs.shape[0] == 0:
        return np.zeros((weights.shape[0], 0), dtype=float)
    left = keys[:, :, pairs[:, 0], :]
    right = keys[:, :, pairs[:, 1], :]
    mean = 0.5 * (left + right)
    d_left = np.abs(np.einsum("ulhd,lhpd->ulhp", query, mean - left))
    d_right = np.abs(np.einsum("ulhd,lhpd->ulhp", query, mean - right))
    cluster_weight = weights[:, :, :, pairs[:, 0]] + weights[:, :, :, pairs[:, 1]]
    score = 0.5 * cluster_weight * (d_left + d_right)
    return score.sum(axis=(1, 2))


def calibrated_gap(
    question_mass,
    key_spread,
    value_spread,
    bits,
    merge_deviation,
    calibration=None,
):
    r"""Calibrated received-minus-lost gap :math:`\Gamma_u`, Eq. (27).

    .. math::
        \Gamma_u=\theta_q\sum_{l,h}\tilde\mu_{l,h}
        \frac{s^K_{l,h}\Delta^K_{g,l,h}+s^V_{l,h}\Delta^V_{g,l,h}}{2^{b_g}-1}
        +\theta_m\sum_{t\in\mathcal M_g}\chi_{u,t}-\theta_e.

    ``question_mass``, ``key_spread`` and ``value_spread`` are arrays of
    shape ``(layers, kv_heads)``. ``bits`` is the group bit width.
    ``merge_deviation`` is :math:`\sum_{t\in\mathcal M_g}\chi_{u,t}` (zero
    when no pair is merged). A negative value means receiving the packet is
    predicted to reduce the answer loss.
    """
    calibration = calibration or DEFAULT_CALIBRATION
    mass = np.asarray(question_mass, dtype=float)
    key_spread = np.asarray(key_spread, dtype=float)
    value_spread = np.asarray(value_spread, dtype=float)
    if mass.shape != key_spread.shape or mass.shape != value_spread.shape:
        raise ValueError("question mass and spreads must share one shape")
    if mass.shape != calibration.key_sensitivity.shape:
        raise ValueError("feature shape does not match the sensitivity tables")
    if int(bits) <= 0:
        raise ValueError("bits must be positive")
    quantizer_term = np.sum(
        mass
        * (
            calibration.key_sensitivity * key_spread
            + calibration.value_sensitivity * value_spread
        )
        / (2.0 ** int(bits) - 1.0)
    )
    return float(
        calibration.theta_q * quantizer_term
        + calibration.theta_m * float(merge_deviation)
        - calibration.theta_e
    )


def merge_threshold(
    kept_positions,
    bits,
    mean_snr,
    duration,
    calibration=None,
    *,
    layers=LAYERS,
    heads=KV_HEADS,
    dim=HEAD_DIM,
    param_bits=PARAM_BITS,
    bandwidth_hz=BANDWIDTH_HZ,
):
    r"""Adaptive merging threshold :math:`\tau_m(b_g)`, Eq. (29).

    .. math::
        \tau_m(b_g)=\frac{\theta_e}{\theta_m}\sum_{u\in g}
        \left[p_{u,m-1}(T_g)-p_{u,m}(T_g)\right].

    The threshold is the calibrated erasure value of the reception-probability
    gain obtained by removing one kept position. A candidate pair is merged
    when its summed deviation is strictly below this threshold. For a
    duration at or below 1e-5 s, both reception probabilities are taken as
    zero and the threshold is zero.
    """
    calibration = calibration or DEFAULT_CALIBRATION
    if int(kept_positions) < 2:
        return 0.0
    duration = float(duration)
    if duration <= 1e-5:
        return 0.0
    kwargs = dict(
        layers=layers,
        heads=heads,
        dim=dim,
        param_bits=param_bits,
        bandwidth_hz=bandwidth_hz,
    )
    before = np.asarray(
        reception_probability_with_overhead(kept_positions, bits, duration, mean_snr, **kwargs),
        dtype=float,
    )
    after = np.asarray(
        reception_probability_with_overhead(kept_positions - 1, bits, duration, mean_snr, **kwargs),
        dtype=float,
    )
    return float(calibration.theta_e / calibration.theta_m * np.sum(after - before))
