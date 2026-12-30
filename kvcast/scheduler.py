"""Deterministic alternating scheduler for one KVCast round (Sections V-A–V-D).

The implementation follows Algorithm 1: for every candidate user partition,
it alternates three rounds of greedy adjacent-pair merging with bit-width
selection and water-filling duration allocation, performs one final merge and
width selection at the resulting durations, and scores the partition with
Eq. (32). The selected partition minimizes Eq. (33).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .channel import (
    BANDWIDTH_HZ,
    HEAD_DIM,
    KV_HEADS,
    LAYERS,
    MAX_RATE,
    PARAM_BITS,
    packet_rate,
    parse_widths,
    reception_probability_with_overhead,
)
from .proxy import (
    DEFAULT_CALIBRATION,
    Calibration,
    merge_threshold,
    pair_deviation,
)


@dataclass(frozen=True)
class RoundData:
    """Precomputed round context available at the base station.

    Attributes
    ----------
    retrieved:
        Boolean array ``(users, positions)``; ``True`` means the user's
        retrieved records include that position.
    keys, values:
        Full-precision chunk KV cache, arrays ``(layers, kv_heads, positions,
        head_dim)``. A position holds one record per layer and KV head.
    question_weights:
        Question-row attention weights ``(users, layers, kv_heads,
        positions)`` summed over query heads that share each KV head.
    pair_deviations:
        Per-user pair deviations :math:`\\chi_{u,t}` of shape
        ``(users, positions // 2)``.
    """

    retrieved: np.ndarray
    keys: np.ndarray
    values: np.ndarray
    question_weights: np.ndarray
    pair_deviations: np.ndarray

    def __post_init__(self):
        retrieved = np.asarray(self.retrieved, dtype=bool)
        keys = np.asarray(self.keys, dtype=float)
        values = np.asarray(self.values, dtype=float)
        weights = np.asarray(self.question_weights, dtype=float)
        deviations = np.asarray(self.pair_deviations, dtype=float)
        if retrieved.ndim != 2 or keys.ndim != 4 or keys.shape != values.shape:
            raise ValueError("invalid round array shapes")
        users = retrieved.shape[0]
        layers, heads, positions, _ = keys.shape
        if weights.shape != (users, layers, heads, positions):
            raise ValueError("question_weights has the wrong shape")
        if deviations.shape != (users, positions // 2):
            raise ValueError("pair_deviations has the wrong shape")
        if np.any(deviations < 0):
            raise ValueError("pair deviations must be nonnegative")
        object.__setattr__(self, "retrieved", retrieved)
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "question_weights", weights)
        object.__setattr__(self, "pair_deviations", deviations)

    @property
    def num_users(self):
        return int(self.retrieved.shape[0])

    @property
    def num_positions(self):
        return int(self.retrieved.shape[1])

    @property
    def num_pairs(self):
        return self.num_positions // 2

    @classmethod
    def from_kv(cls, retrieved, keys, values, question_query, question_weights):
        """Build round data and evaluate every pair deviation from the cache.

        ``question_query`` is the score-domain query
        :math:`W_Q\\mathrm{LN}(h)/\\sqrt d`, with shape ``(users, layers,
        kv_heads, head_dim)``.
        """
        retrieved = np.asarray(retrieved, dtype=bool)
        positions = np.asarray(keys).shape[2]
        pairs = np.stack(
            [np.arange(positions // 2) * 2, np.arange(positions // 2) * 2 + 1],
            axis=1,
        ).astype(int)
        deviations = pair_deviation(question_query, keys, question_weights, pairs)
        return cls(retrieved, keys, values, question_weights, deviations)


@dataclass(frozen=True)
class SchedulerConfig:
    """Fixed numerical controls of Algorithm 1."""

    widths: tuple[int, ...] = tuple(range(2, 9))
    iterations: int = 3
    duration_min: float = 1e-6
    silent_duration: float = 1e-5
    grid_points: int = 800
    bisection_steps: int = 200
    layers: int = LAYERS
    kv_heads: int = KV_HEADS
    head_dim: int = HEAD_DIM
    param_bits: int = PARAM_BITS
    bandwidth_hz: float = BANDWIDTH_HZ

    def __post_init__(self):
        object.__setattr__(self, "widths", parse_widths(self.widths))
        if self.iterations <= 0 or self.grid_points < 2 or self.bisection_steps <= 0:
            raise ValueError("iterations, grid points and bisection steps must be positive")
        if not 0 < self.duration_min <= self.silent_duration:
            raise ValueError("durations must satisfy 0 < minimum <= silent gate")


@dataclass(frozen=True)
class GroupDesign:
    """Merge, bit-width and duration decision for one multicast group."""

    members: tuple[int, ...]
    bits: int
    merged_pairs: tuple[int, ...]
    initial_positions: int
    kept_positions: int
    duration: float
    proxy_score: float
    gaps: tuple[float, ...]

    @property
    def num_merges(self):
        return len(self.merged_pairs)


@dataclass(frozen=True)
class PartitionResult:
    """Design and proxy score of one candidate user partition."""

    groups: tuple[GroupDesign, ...]
    score: float


@dataclass(frozen=True)
class ScheduleResult:
    """Selected groups plus the evaluated candidate partitions."""

    groups: tuple[GroupDesign, ...]
    score: float
    candidates: tuple[PartitionResult, ...]


@dataclass(frozen=True)
class _GroupStats:
    members: tuple[int, ...]
    positions: np.ndarray
    key_spread: np.ndarray
    value_spread: np.ndarray
    question_mass: np.ndarray
    pair_deviations: np.ndarray
    candidate_pairs: tuple[int, ...]
    order: tuple[int, ...]


def _normalise_users(users):
    values = tuple(int(u) for u in users)
    if not values or len(set(values)) != len(values):
        raise ValueError("a group must hold distinct user indices")
    return values


def _group_stats(data: RoundData, members):
    members = _normalise_users(members)
    visibility = data.retrieved[list(members)]
    union = np.flatnonzero(visibility.any(axis=0))
    if union.size == 0:
        raise ValueError("a group with no retrieved records has no packet")
    keys = data.keys[:, :, union, :]
    values = data.values[:, :, union, :]
    key_spread = (keys.max(axis=2) - keys.min(axis=2)).mean(axis=2)
    value_spread = (values.max(axis=3) - values.min(axis=3)).mean(axis=2)
    mass = data.question_weights[list(members)][:, :, :, union].sum(axis=3)
    candidate = tuple(
        int(t)
        for t in range(data.num_pairs)
        if visibility[:, 2 * t].any()
        and visibility[:, 2 * t + 1].any()
        and np.array_equal(visibility[:, 2 * t], visibility[:, 2 * t + 1])
    )
    deviations = data.pair_deviations[list(members)]
    if candidate:
        totals = deviations[:, list(candidate)].sum(axis=0)
        ranked = np.argsort(totals, kind="stable")
        order = tuple(candidate[int(i)] for i in ranked)
    else:
        order = ()
    return _GroupStats(
        members=members,
        positions=union,
        key_spread=np.asarray(key_spread, dtype=float),
        value_spread=np.asarray(value_spread, dtype=float),
        question_mass=np.asarray(mass, dtype=float),
        pair_deviations=np.asarray(deviations, dtype=float),
        candidate_pairs=candidate,
        order=order,
    )


def _reception_at(kept_positions, bits, duration, mean_snr, cfg, param_bits=None):
    """Reception probabilities with the silent-duration gate."""
    mean_snr = np.asarray(mean_snr, dtype=float)
    duration = np.asarray(duration, dtype=float)
    active = duration > cfg.silent_duration
    param = cfg.param_bits if param_bits is None else param_bits
    probabilities = np.asarray(
        reception_probability_with_overhead(
            kept_positions,
            bits,
            np.where(active, duration, 1.0),
            mean_snr,
            layers=cfg.layers,
            heads=cfg.kv_heads,
            dim=cfg.head_dim,
            param_bits=param,
            bandwidth_hz=cfg.bandwidth_hz,
        ),
        dtype=float,
    )
    return np.where(active, probabilities, 0.0)


def _select_at_width(
    stats,
    bits,
    duration,
    mean_snr,
    calibration,
    cfg,
    *,
    allow_merge=True,
    param_bits=None,
):
    """Greedy merging and Eq. (27) gaps for one fixed group and bit width."""
    members = stats.members
    snrs = np.asarray(mean_snr, dtype=float)[list(members)]
    mass = stats.question_mass
    denominator = 2.0 ** int(bits) - 1.0
    quantized = (
        mass
        * (
            calibration.key_sensitivity * stats.key_spread
            + calibration.value_sensitivity * stats.value_spread
        )
        / denominator
    ).sum(axis=(1, 2))
    base = calibration.theta_q * quantized
    initial = int(stats.positions.size)
    kept = initial
    merged = []
    accumulated = np.zeros(len(members), dtype=float)
    param = cfg.param_bits if param_bits is None else param_bits
    if allow_merge:
        for t in stats.order:
            chi_sum = float(stats.pair_deviations[:, t].sum())
            tau = merge_threshold(
                kept,
                bits,
                snrs,
                duration,
                calibration,
                layers=cfg.layers,
                heads=cfg.kv_heads,
                dim=cfg.head_dim,
                param_bits=param,
                bandwidth_hz=cfg.bandwidth_hz,
            )
            if chi_sum < tau:
                merged.append(int(t))
                kept -= 1
                accumulated += stats.pair_deviations[:, t]
            else:
                break
    gaps = base + calibration.theta_m * accumulated - calibration.theta_e
    probability = _reception_at(kept, bits, duration, snrs, cfg, param_bits=param)
    score = float(np.dot(probability, gaps))
    return GroupDesign(
        members=members,
        bits=int(bits),
        merged_pairs=tuple(merged),
        initial_positions=initial,
        kept_positions=kept,
        duration=float(duration),
        proxy_score=score,
        gaps=tuple(float(x) for x in gaps),
    )


def _choose_group(
    stats,
    duration,
    mean_snr,
    calibration,
    cfg,
    *,
    widths=None,
    allow_merge=True,
    param_bits=None,
):
    widths = cfg.widths if widths is None else parse_widths(widths)
    designs = [
        _select_at_width(
            stats,
            b,
            duration,
            mean_snr,
            calibration,
            cfg,
            allow_merge=allow_merge,
            param_bits=param_bits,
        )
        for b in widths
    ]
    return min(designs, key=lambda design: (design.proxy_score, -design.bits))


def _group_slope(
    kept_positions,
    bits,
    gaps,
    snrs,
    grid,
    cfg,
    param_bits,
):
    """Marginal decrease of the proxy score over a duration grid, Eq. (36)."""
    rates = np.asarray(
        packet_rate(
            kept_positions,
            bits,
            grid,
            layers=cfg.layers,
            heads=cfg.kv_heads,
            dim=cfg.head_dim,
            param_bits=param_bits,
            bandwidth_hz=cfg.bandwidth_hz,
        ),
        dtype=float,
    )[None, :]
    probabilities = np.asarray(
        _reception_at(
            kept_positions, bits, grid, snrs[:, None], cfg, param_bits=param_bits
        ),
        dtype=float,
    )
    if probabilities.ndim == 1:
        probabilities = probabilities[None, :]
    usable = (rates <= MAX_RATE) & (probabilities > 0)
    safe_rate = np.where(usable, rates, 0.0)
    derivative = np.where(
        usable,
        probabilities
        * math.log(2.0)
        * np.exp2(safe_rate)
        * (rates / grid[None, :])
        / snrs[:, None],
        0.0,
    )
    return -(np.asarray(gaps, dtype=float)[:, None] * derivative).sum(axis=0)


def _grid_duration(slopes, grid, zeta, tmin):
    eligible = np.flatnonzero(slopes >= zeta)
    return float(grid[eligible[-1]]) if eligible.size else float(tmin)


def waterfill_duration(
    groups,
    gaps,
    kept_positions,
    bits,
    mean_snr,
    budget,
    calibration=None,
    config=None,
    *,
    param_bits=None,
):
    r"""Water-filling transmission-duration allocation, Eqs. (35)–(38).

    Parameters
    ----------
    groups:
        Sequence of user-index sequences, one per group.
    gaps:
        Sequence aligned with ``groups``; ``gaps[g][i]`` is
        :math:`\Gamma_u` for member ``i`` of group ``g``.
    kept_positions, bits:
        Per-group kept positions per layer/head and selected bit width.
    mean_snr:
        Linear mean SNR for every user.
    budget:
        Total transmission-duration budget :math:`B`.
    param_bits:
        Quantizer-parameter bits per parameter; defaults to ``config``.

    The active set :math:`\mathcal A` holds groups with at least one member
    whose gap is negative. Every inactive group receives 1e-6 s. Active
    groups use the 800-point geometric grid from 1e-6 s to ``budget`` and
    200 geometric-midpoint bisection steps on the multiplier in
    ``[1e-18, 1e18]``. The resulting grid durations are scaled by Eq. (38)
    to fill the remaining budget. If no group is active, all groups keep
    the minimum duration, as stated in Section V-C.
    """
    calibration = calibration or DEFAULT_CALIBRATION
    cfg = config or SchedulerConfig()
    groups = [tuple(int(u) for u in g) for g in groups]
    count = len(groups)
    if count == 0:
        raise ValueError("at least one group is required")
    if not (len(gaps) == len(kept_positions) == len(bits) == count):
        raise ValueError("group inputs must have equal lengths")
    budget = float(budget)
    tmin = cfg.duration_min
    if budget < tmin * count:
        raise ValueError("budget is below the sum of minimum durations")
    mean_snr = np.asarray(mean_snr, dtype=float)
    if mean_snr.ndim != 1 or np.any(mean_snr <= 0):
        raise ValueError("mean_snr must be a positive vector")
    param = cfg.param_bits if param_bits is None else param_bits
    active = []
    for index, (members, group_gaps) in enumerate(zip(groups, gaps)):
        group_gaps = np.asarray(group_gaps, dtype=float)
        if group_gaps.shape != (len(members),):
            raise ValueError("each gap vector must align with its group members")
        if np.any(group_gaps < 0):
            active.append(index)
    durations = np.full(count, tmin, dtype=float)
    if not active:
        return durations
    room = budget - tmin * (count - len(active))
    if room <= 0:
        raise ValueError("no budget remains after assigning minimum durations")
    grid = np.geomspace(tmin, budget, cfg.grid_points)
    slopes = {}
    for index in active:
        members = groups[index]
        snrs = mean_snr[list(members)]
        slopes[index] = _group_slope(
            int(kept_positions[index]),
            int(bits[index]),
            np.asarray(gaps[index], dtype=float),
            snrs,
            grid,
            cfg,
            param,
        )
    low, high = 1e-18, 1e18
    for _ in range(cfg.bisection_steps):
        multiplier = math.sqrt(low * high)
        total = sum(
            _grid_duration(slopes[index], grid, multiplier, tmin) for index in active
        )
        if total > room:
            low = multiplier
        else:
            high = multiplier
    multiplier = math.sqrt(low * high)
    raw = {
        index: _grid_duration(slopes[index], grid, multiplier, tmin) for index in active
    }
    denominator = sum(raw.values())
    for index in active:
        durations[index] = raw[index] / denominator * room
    return durations


def all_partitions(users):
    """Yield every set partition of ``users`` in deterministic order."""
    users = list(users)
    if not users:
        yield []
        return
    first, rest = users[0], users[1:]
    for sub in all_partitions(rest):
        yield [(first,)] + sub
        for i in range(len(sub)):
            yield sub[:i] + [tuple(sorted((first,) + sub[i]))] + sub[i + 1 :]


def restricted_partitions(clusters):
    """Cluster-respecting candidates from Section V-B.

    Each cluster is either kept together or split into single-user groups;
    the single group of all users is also included. Duplicate partitions
    are removed while preserving order.
    """
    clusters = [tuple(sorted(int(u) for u in cluster)) for cluster in clusters]
    if not clusters or any(not cluster for cluster in clusters):
        raise ValueError("clusters must be nonempty")
    flat = [u for cluster in clusters for u in cluster]
    if len(flat) != len(set(flat)):
        raise ValueError("user clusters must be disjoint")
    raw = []
    for choice in itertools.product((0, 1), repeat=len(clusters)):
        partition = []
        for cluster, split in zip(clusters, choice):
            if split == 0:
                partition.append(cluster)
            else:
                partition.extend((u,) for u in cluster)
        raw.append(partition)
    raw.append([tuple(sorted(flat))])
    seen = set()
    result = []
    for partition in raw:
        canonical = tuple(sorted(partition))
        if canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return result


def _normalise_partition(partition, num_users):
    groups = tuple(tuple(int(u) for u in group) for group in partition)
    flat = [u for group in groups for u in group]
    if sorted(flat) != list(range(num_users)):
        raise ValueError("candidate partitions must cover every user exactly once")
    return groups


def _evaluate_partition(
    data,
    partition,
    mean_snr,
    budget,
    calibration,
    cfg,
    stats_cache,
    *,
    widths=None,
    allow_merge=True,
    param_bits=None,
):
    def stats_for(members):
        if members not in stats_cache:
            stats_cache[members] = _group_stats(data, members)
        return stats_cache[members]

    count = len(partition)
    durations = np.full(count, float(budget) / count)
    for _ in range(cfg.iterations):
        designs = [
            _choose_group(
                stats_for(members),
                durations[index],
                mean_snr,
                calibration,
                cfg,
                widths=widths,
                allow_merge=allow_merge,
                param_bits=param_bits,
            )
            for index, members in enumerate(partition)
        ]
        durations = waterfill_duration(
            partition,
            [design.gaps for design in designs],
            [design.kept_positions for design in designs],
            [design.bits for design in designs],
            mean_snr,
            budget,
            calibration,
            cfg,
            param_bits=param_bits,
        )
    final = tuple(
        _choose_group(
            stats_for(members),
            durations[index],
            mean_snr,
            calibration,
            cfg,
            widths=widths,
            allow_merge=allow_merge,
            param_bits=param_bits,
        )
        for index, members in enumerate(partition)
    )
    score = float(sum(design.proxy_score for design in final))
    return PartitionResult(groups=final, score=score)


def _select_candidate_index(results, group_counts):
    """Minimum score, then fewer groups, then earlier candidate."""
    return min(
        range(len(results)),
        key=lambda index: (results[index].score, group_counts[index], index),
    )


def schedule(
    data,
    mean_snr,
    budget,
    candidate_partitions=None,
    calibration=None,
    config=None,
    *,
    widths=None,
    allow_merge=True,
    param_bits=None,
):
    r"""Run Algorithm 1 and select the best candidate partition.

    Every candidate is evaluated by alternating merging/bit-width selection
    and duration allocation for ``config.iterations`` rounds, followed by a
    final merge/width selection at the last durations. The selected group
    set minimizes Eq. (32); exact ties prefer fewer groups and then the
    earlier candidate in the supplied sequence.

    ``widths``, ``allow_merge`` and ``param_bits`` default to the paper's
    full KVCast setting. Fixed-width or no-merge settings are useful for
    baseline evaluations and ablations.
    """
    calibration = calibration or DEFAULT_CALIBRATION
    cfg = config or SchedulerConfig()
    snrs = np.asarray(mean_snr, dtype=float)
    if snrs.shape != (data.num_users,) or np.any(snrs <= 0):
        raise ValueError("mean_snr must be one positive value per user")
    if float(budget) <= 0:
        raise ValueError("budget must be positive")
    if candidate_partitions is None:
        if data.num_users > 4:
            raise ValueError("pass candidate_partitions for more than four users")
        candidates = [tuple(p) for p in all_partitions(range(data.num_users))]
    else:
        candidates = list(candidate_partitions)
    if not candidates:
        raise ValueError("at least one candidate partition is required")
    stats_cache = {}
    results = []
    normalised = []
    for partition in candidates:
        clean = _normalise_partition(partition, data.num_users)
        normalised.append(clean)
        results.append(
            _evaluate_partition(
                data,
                clean,
                snrs,
                float(budget),
                calibration,
                cfg,
                stats_cache,
                widths=widths,
                allow_merge=allow_merge,
                param_bits=param_bits,
            )
        )
    best = _select_candidate_index(
        results, [len(partition) for partition in normalised]
    )
    return ScheduleResult(
        groups=results[best].groups,
        score=results[best].score,
        candidates=tuple(results),
    )
