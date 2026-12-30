"""Unit and end-to-end tests of the KVCast core reference release."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo import BUDGETS, CLUSTERS, SNR_DB, linear_snr, make_synthetic_round  # noqa: E402
from kvcast import (  # noqa: E402
    BANDWIDTH_HZ,
    DEFAULT_CALIBRATION,
    HEAD_DIM,
    KV_HEADS,
    LAYERS,
    PARAM_BITS,
    Calibration,
    PartitionResult,
    RoundData,
    SchedulerConfig,
    all_partitions,
    calibrated_gap,
    merge_threshold,
    pair_deviation,
    reception_probability,
    reception_probability_with_overhead,
    restricted_partitions,
    schedule,
    spectral_efficiency,
    total_packet_bits,
    waterfill_duration,
)
from kvcast.scheduler import (  # noqa: E402
    _group_stats,
    _select_candidate_index,
)


def toy_round(seed=7, users=2, positions=16):
    """Round with controlled shapes and arbitrary nonnegative pair deviations."""
    rng = np.random.default_rng(seed)
    retrieved = np.zeros((users, positions), dtype=bool)
    retrieved[0] = True
    if users > 1:
        retrieved[1, : positions // 2] = True
    keys = rng.normal(size=(LAYERS, KV_HEADS, positions, HEAD_DIM))
    values = rng.normal(size=(LAYERS, KV_HEADS, positions, HEAD_DIM))
    weights = np.zeros((users, LAYERS, KV_HEADS, positions))
    for user in range(users):
        mask = retrieved[user]
        weights[user][:, :, mask] = 0.8 / mask.sum()
    deviations = rng.uniform(0.01, 0.5, size=(users, positions // 2))
    return RoundData(retrieved, keys, values, weights, deviations)


# ---------------------------------------------------------------------------
# Equations (4), (5) and (28): rate, packet length, reception probability
# ---------------------------------------------------------------------------


def test_eq4_spectral_efficiency_identity():
    for representatives, bits, duration in [
        (LAYERS * KV_HEADS * 48, 4, 0.75),
        (112, 8, 0.25),
        (280, 2, 2.0),
    ]:
        expected = 2.0 * HEAD_DIM * representatives * bits / (
            BANDWIDTH_HZ * duration
        )
        got = spectral_efficiency(representatives, bits, duration)
        assert got == pytest.approx(expected, rel=1e-15)
    # With L=28, H=2, d=128 and W=29.36 MHz, the physical rate is
    # m*b*2*128*28*2/(29.36e6*T), about m*b/(2047.99*T), where m is kept
    # positions per layer and head.
    m, bits, duration = 48, 5, 1.3
    direct = spectral_efficiency(LAYERS * KV_HEADS * m, bits, duration)
    expected = m * bits * 2 * HEAD_DIM * LAYERS * KV_HEADS / (
        BANDWIDTH_HZ * duration
    )
    assert direct == pytest.approx(expected, rel=1e-15)
    assert direct == pytest.approx(m * bits / (2047.99107 * duration), rel=1e-6)


def test_eq28_total_bits_and_reception_identity():
    for m, bits, duration, snr in [
        (48, 4, 0.5, 3.981071705534973),
        (37, 2, 0.384, 1.0),
        (80, 8, 2.0, 10.0),
    ]:
        expected_bits = 2 * LAYERS * KV_HEADS * (
            m * (HEAD_DIM * bits + PARAM_BITS) + HEAD_DIM * PARAM_BITS
        )
        nbits = total_packet_bits(m, bits)
        assert nbits == expected_bits
        rate = expected_bits / (BANDWIDTH_HZ * duration)
        expected_probability = math.exp(-(2.0**rate - 1.0) / snr)
        got = reception_probability_with_overhead(m, bits, duration, snr)
        assert float(got) == pytest.approx(expected_probability, rel=1e-14)
        assert float(got) == pytest.approx(
            float(reception_probability(rate, snr)), rel=1e-14
        )
        assert float(got) < float(
            reception_probability(
                spectral_efficiency(LAYERS * KV_HEADS * m, bits, duration), snr
            )
        )


def test_eq5_reception_probability_limits_and_monotonicity():
    rates = np.array([0.0, 0.1, 0.5, 1.0])
    fast = reception_probability(rates, 5.0)
    slow = reception_probability(rates, 1.0)
    assert fast[0] == pytest.approx(1.0)
    assert np.all(np.diff(fast) < 0.0)
    assert np.all(np.diff(slow) < 0.0)
    assert np.all(slow[1:] < fast[1:])
    assert reception_probability(100.0, 1.0) == 0.0
    for rate in (0.0, 0.2, 1.0):
        assert float(reception_probability(rate, 2.0)) == pytest.approx(
            math.exp(-(2.0**rate - 1.0) / 2.0), rel=1e-15
        )


# ---------------------------------------------------------------------------
# Equation (26): pair deviation from question-row attention
# ---------------------------------------------------------------------------


def test_eq26_pair_deviation_manual():
    keys = np.array(
        [[[[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 2.0]]]]
    )  # (L=1, H=1, P=4, d=2)
    values = np.zeros_like(keys)
    query = np.array([[[0.5, -0.25]]])  # (L=1, H=1, d=2), already /sqrt(d)
    weights = np.array(
        [[[[0.1, 0.2, 0.3, 0.0]]], [[[0.0, 0.0, 0.0, 0.0]]]]
    )
    pairs = np.array([[0, 1], [2, 3]])
    got = pair_deviation(query, keys, weights, pairs)
    # Pair 0: mean=(2,0); deviations |q.(2,0-1,0)|=.5, |q.(2,0-3,0)|=.5;
    # cluster weight .1+.2=.3; chi=.3/2*(.5+.5)=.15.
    # Pair 1: equal keys -> zero despite positive weights.
    np.testing.assert_allclose(got, [[0.15, 0.0], [0.0, 0.0]], atol=1e-15)
    doubled = pair_deviation(2.0 * query, keys, weights, pairs)
    np.testing.assert_allclose(doubled, 2.0 * got, atol=1e-15)
    assert np.all(got >= 0.0)
    retrieved = np.array([[True, True, True, True], [False] * 4])
    round_data = RoundData.from_kv(retrieved, keys, values, query, weights)
    np.testing.assert_allclose(round_data.pair_deviations, got, atol=1e-15)


# ---------------------------------------------------------------------------
# Equation (27): calibrated gap
# ---------------------------------------------------------------------------


def test_eq27_calibrated_gap_identity_and_defaults():
    cal = Calibration()
    assert cal.theta_e == 22.52
    assert cal.theta_q == 2.27e-3
    assert cal.theta_m == 0.669
    assert cal.key_sensitivity.shape == (28, 2)
    assert cal.value_sensitivity.shape == (28, 2)
    rng = np.random.default_rng(11)
    mass = rng.uniform(0.0, 0.1, size=(28, 2))
    key_spread = rng.uniform(0.5, 4.0, size=(28, 2))
    value_spread = rng.uniform(1.0, 6.0, size=(28, 2))
    bits, merge_dev = 4, 0.137
    manual = 0.0
    for layer in range(28):
        for head in range(2):
            manual += mass[layer, head] * (
                cal.key_sensitivity[layer, head] * key_spread[layer, head]
                + cal.value_sensitivity[layer, head] * value_spread[layer, head]
            ) / (2**bits - 1)
    expected = 2.27e-3 * manual + 0.669 * merge_dev - 22.52
    got = calibrated_gap(mass, key_spread, value_spread, bits, merge_dev)
    assert got == pytest.approx(expected, rel=1e-14, abs=1e-14)
    assert calibrated_gap(
        mass, key_spread, value_spread, bits, merge_dev + 0.5
    ) == pytest.approx(got + 0.669 * 0.5, rel=1e-14)
    assert calibrated_gap(
        mass, key_spread, value_spread, bits + 1, merge_dev
    ) < got
    assert calibrated_gap(
        mass, key_spread, value_spread, bits, 0.0
    ) == pytest.approx(got - 0.669 * merge_dev, rel=1e-14)


# ---------------------------------------------------------------------------
# Equation (29): adaptive merge threshold
# ---------------------------------------------------------------------------


def test_eq29_merge_threshold_identity_and_silent_gate():
    cal = DEFAULT_CALIBRATION
    snrs = np.array([10.0**1.5, 3.981071705534973, 1.0])
    m, bits, duration = 40, 3, 0.4
    expected = 22.52 / 0.669 * sum(
        float(reception_probability_with_overhead(m - 1, bits, duration, snr))
        - float(reception_probability_with_overhead(m, bits, duration, snr))
        for snr in snrs
    )
    got = merge_threshold(m, bits, snrs, duration)
    assert got == pytest.approx(expected, rel=1e-14, abs=1e-15)
    assert got > 0.0
    assert merge_threshold(m, bits, snrs, 1e-5) == 0.0
    assert merge_threshold(m, bits, snrs, 5e-6) == 0.0
    assert merge_threshold(1, bits, snrs, duration) == 0.0
    # A weaker group gains more reception probability when its packet shortens.
    weak = merge_threshold(m, bits, np.array([1.0]), duration)
    strong = merge_threshold(m, bits, np.array([10.0**1.5]), duration)
    assert weak > strong
    # The formula is local: a shorter packet has a larger continuation gain.
    assert merge_threshold(20, bits, snrs, duration) == pytest.approx(
        22.52 / 0.669 * sum(
            float(reception_probability_with_overhead(19, bits, duration, snr))
            - float(reception_probability_with_overhead(20, bits, duration, snr))
            for snr in snrs
        ),
        rel=1e-14,
    )


# ---------------------------------------------------------------------------
# Equations (35)–(38): water-filling duration allocation
# ---------------------------------------------------------------------------


def _literal_waterfill(groups, gaps, kept, bits, snrs, budget, cfg):
    """Independent literal transcription of Eqs. (35)–(38)."""
    tmin = cfg.duration_min
    grid = np.geomspace(tmin, budget, cfg.grid_points)
    active = [g for g in range(len(groups)) if min(gaps[g]) < 0]
    out = np.full(len(groups), tmin, dtype=float)
    if not active:
        return out
    room = budget - tmin * (len(groups) - len(active))

    def slope(g, duration):
        total = 0.0
        for u, gamma in zip(groups[g], gaps[g]):
            if duration <= cfg.silent_duration:
                continue
            p = float(
                reception_probability_with_overhead(
                    kept[g],
                    bits[g],
                    duration,
                    snrs[u],
                    layers=cfg.layers,
                    heads=cfg.kv_heads,
                    dim=cfg.head_dim,
                    param_bits=cfg.param_bits,
                    bandwidth_hz=cfg.bandwidth_hz,
                )
            )
            rate = total_packet_bits(
                kept[g],
                bits[g],
                layers=cfg.layers,
                heads=cfg.kv_heads,
                dim=cfg.head_dim,
                param_bits=cfg.param_bits,
            ) / (cfg.bandwidth_hz * duration)
            if p == 0.0 or rate > 60.0:
                continue
            dp_dt = (
                p
                * math.log(2.0)
                * (2.0**rate)
                * (rate / duration)
                / snrs[u]
            )
            total += -gamma * dp_dt
        return total

    slopes = {
        g: np.array([slope(g, duration) for duration in grid]) for g in active
    }

    def grid_duration(g, multiplier):
        ok = np.flatnonzero(slopes[g] >= multiplier)
        return float(grid[ok[-1]]) if len(ok) else tmin

    low, high = 1e-18, 1e18
    for _ in range(cfg.bisection_steps):
        multiplier = math.sqrt(low * high)
        if sum(grid_duration(g, multiplier) for g in active) > room:
            low = multiplier
        else:
            high = multiplier
    multiplier = math.sqrt(low * high)
    raw = {g: grid_duration(g, multiplier) for g in active}
    for g in active:
        out[g] = raw[g] / sum(raw.values()) * room
    return out


def test_eq35_to_38_waterfill_literal_and_budget():
    cfg = SchedulerConfig()
    groups = [(0, 1), (2, 3), (4,)]
    gaps = [(-5.0, -1.0), (-2.0, 0.5), (0.3,)]
    snrs = np.array([31.622776601683793] * 4 + [1.0])
    kept = [40, 30, 12]
    bits = [4, 3, 8]
    budget = 1.25
    got = waterfill_duration(groups, gaps, kept, bits, snrs, budget, config=cfg)
    expected = _literal_waterfill(groups, gaps, kept, bits, snrs, budget, cfg)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
    assert got[2] == cfg.duration_min
    assert got[0] > cfg.duration_min and got[1] > cfg.duration_min
    assert got.sum() == pytest.approx(budget, abs=1e-12)


def test_waterfill_minimum_inactive_and_equal_split():
    cfg = SchedulerConfig()
    snrs = np.array([2.0, 2.0, 2.0])
    # One active group absorbs the budget remaining after the minimum durations.
    got = waterfill_duration(
        [(0,), (1,), (2,)],
        [(-3.0,), (0.2,), (1.0,)],
        [20, 20, 20],
        [4, 4, 4],
        snrs,
        0.8,
        config=cfg,
    )
    np.testing.assert_allclose(
        got, [0.8 - 2 * cfg.duration_min, cfg.duration_min, cfg.duration_min], atol=1e-15
    )
    assert got.sum() == pytest.approx(0.8, abs=1e-12)
    # Identical active groups receive identical durations.
    equal = waterfill_duration(
        [(0,), (1,)],
        [(-2.0,), (-2.0,)],
        [25, 25],
        [5, 5],
        snrs[:2],
        1.0,
        config=cfg,
    )
    assert equal[0] == pytest.approx(equal[1], rel=1e-12)
    assert equal.sum() == pytest.approx(1.0, abs=1e-12)
    # With no active group, every group keeps the minimum duration.
    idle = waterfill_duration(
        [(0,), (1,)],
        [(0.1,), (0.2,)],
        [25, 25],
        [5, 5],
        snrs[:2],
        1.0,
        config=cfg,
    )
    np.testing.assert_allclose(idle, [cfg.duration_min, cfg.duration_min])


# ---------------------------------------------------------------------------
# Equations (29)–(30): greedy merging and bit-width selection
# ---------------------------------------------------------------------------


def test_pair_order_keeps_sequence_order_on_ties():
    data = toy_round(seed=3, users=2, positions=16)
    sums = np.array([0.3, 0.3, 0.6, 0.6, 0.9, 0.2, 0.8, 1.0])
    deviations = np.zeros((2, 8))
    deviations[0] = sums
    data = RoundData(
        data.retrieved, data.keys, data.values, data.question_weights, deviations
    )
    stats = _group_stats(data, (0, 1))
    assert stats.candidate_pairs == tuple(range(8))
    expected = tuple(np.argsort(sums, kind="stable").tolist())
    assert stats.order == expected
    assert stats.order[:3] == (5, 0, 1)
    # Only pairs visible to the same members of the group are candidates.
    singleton_stats = _group_stats(data, (1,))
    assert singleton_stats.candidate_pairs == (0, 1, 2, 3)


def test_eq29_greedy_merges_are_ordered_threshold_prefix():
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    cfg = SchedulerConfig()
    result = schedule(data, snr, 0.5, restricted_partitions(CLUSTERS), config=cfg)
    channel_kwargs = dict(
        layers=cfg.layers,
        heads=cfg.kv_heads,
        dim=cfg.head_dim,
        param_bits=cfg.param_bits,
        bandwidth_hz=cfg.bandwidth_hz,
    )
    merged_seen = 0
    for design in result.groups:
        stats = _group_stats(data, design.members)
        snrs = snr[list(design.members)]
        assert tuple(design.merged_pairs) == stats.order[: len(design.merged_pairs)]
        kept = design.initial_positions
        for t in design.merged_pairs:
            chi_sum = float(stats.pair_deviations[:, t].sum())
            tau = merge_threshold(
                kept,
                design.bits,
                snrs,
                design.duration,
                **channel_kwargs,
            )
            assert chi_sum < tau
            kept -= 1
            merged_seen += 1
        assert kept == design.kept_positions
        if len(design.merged_pairs) < len(stats.order):
            next_t = stats.order[len(design.merged_pairs)]
            chi_sum = float(stats.pair_deviations[:, next_t].sum())
            tau = merge_threshold(
                design.kept_positions,
                design.bits,
                snrs,
                design.duration,
                **channel_kwargs,
            )
            assert chi_sum >= tau
    assert merged_seen > 0


def test_eq30_width_selection_minimizes_proxy_score():
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    cfg = SchedulerConfig()
    candidate = [tuple((u,) for u in range(8))]
    scores = {}
    for bits in cfg.widths:
        fixed = schedule(
            data, snr, 1.0, candidate, config=cfg, widths=(bits,), allow_merge=False
        )
        scores[bits] = fixed.score
    chosen = schedule(
        data, snr, 1.0, candidate, config=cfg, widths=cfg.widths, allow_merge=False
    )
    best_score = min(scores.values())
    assert chosen.score == pytest.approx(best_score, rel=1e-15, abs=1e-15)
    best_bits = max(b for b, score in scores.items() if score == best_score)
    assert chosen.groups[0].bits == best_bits


def test_eq30_tie_takes_largest_width_and_silent_gate():
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    cfg = SchedulerConfig()
    # At the 1e-5 s silent gate every reception probability is zero, so every
    # width ties at score zero: the largest width must be chosen; merging
    # stops because the threshold is zero.
    result = schedule(
        data,
        snr,
        1e-5,
        [(tuple(range(8)),)],
        config=cfg,
    )
    design = result.groups[0]
    assert design.duration == pytest.approx(1e-5, abs=1e-16)
    assert design.bits == max(cfg.widths)
    assert design.merged_pairs == ()
    assert design.proxy_score == 0.0


# ---------------------------------------------------------------------------
# Equation (32), Eq. (33), Algorithm 1, and tie rules for partitions
# ---------------------------------------------------------------------------


def test_eq32_partition_score_is_sum_of_group_scores():
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    cfg = SchedulerConfig()
    result = schedule(data, snr, 0.75, restricted_partitions(CLUSTERS), config=cfg)
    for candidate in result.candidates:
        assert candidate.score == pytest.approx(
            sum(group.proxy_score for group in candidate.groups), abs=1e-12
        )
        for group in candidate.groups:
            # Eq. (32) group contribution: sum_u p_u * Gamma_u.
            p = reception_probability_with_overhead(
                group.kept_positions,
                group.bits,
                group.duration,
                snr[list(group.members)],
                layers=cfg.layers,
                heads=cfg.kv_heads,
                dim=cfg.head_dim,
                param_bits=cfg.param_bits,
                bandwidth_hz=cfg.bandwidth_hz,
            )
            assert group.proxy_score == pytest.approx(
                float(np.dot(p, group.gaps)), rel=1e-13, abs=1e-13
            )


def test_eq33_partition_selection_ties_prefer_fewer_groups_then_earlier():
    def result(score):
        return PartitionResult(groups=(), score=score)

    equal = [result(0.0), result(0.0), result(0.0)]
    assert _select_candidate_index(equal, [1, 2, 1]) == 0
    assert _select_candidate_index(equal, [3, 1, 2]) == 1
    assert _select_candidate_index(equal, [1, 1, 2]) == 0
    assert _select_candidate_index([result(-1.0), result(-0.5)], [4, 1]) == 0
    assert _select_candidate_index([result(0.5), result(-0.5)], [1, 4]) == 1


def test_algorithm1_candidates_and_budget_conservation():
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    cfg = SchedulerConfig()
    candidates = restricted_partitions(CLUSTERS)
    assert len(candidates) == 5
    assert len(list(all_partitions(range(4)))) == 15
    result = schedule(data, snr, 1.0, candidates, config=cfg)
    assert len(result.candidates) == len(candidates)
    assert result.score == min(candidate.score for candidate in result.candidates)
    selected = min(
        range(len(result.candidates)),
        key=lambda i: (
            result.candidates[i].score,
            len(candidates[i]),
            i,
        ),
    )
    assert result.groups == result.candidates[selected].groups
    for candidate in result.candidates:
        assert sum(group.duration for group in candidate.groups) == pytest.approx(
            1.0, abs=1e-12
        )
        covered = [u for group in candidate.groups for u in group.members]
        assert sorted(covered) == list(range(8))
    covered = [u for group in result.groups for u in group.members]
    assert sorted(covered) == list(range(8))
    assert sum(group.duration for group in result.groups) == pytest.approx(
        1.0, abs=1e-12
    )


def test_duration_budget_for_every_delay_budget_and_baselines():
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    cfg = SchedulerConfig()
    candidates = restricted_partitions(CLUSTERS)
    for budget in BUDGETS:
        full = schedule(data, snr, budget, candidates, config=cfg)
        multicast = schedule(
            data,
            snr,
            budget,
            [(tuple(range(8)),)],
            config=cfg,
            widths=(8,),
            allow_merge=False,
            param_bits=0,
        )
        unicast = schedule(
            data,
            snr,
            budget,
            [tuple((u,) for u in range(8))],
            config=cfg,
            widths=(8,),
            allow_merge=False,
            param_bits=0,
        )
        for result in (full, multicast, unicast):
            assert sum(group.duration for group in result.groups) == pytest.approx(
                budget, abs=1e-12
            )
            assert all(group.duration > 0.0 for group in result.groups)


# ---------------------------------------------------------------------------
# Monotonicity checks
# ---------------------------------------------------------------------------


def test_monotonicity_of_reception_and_gap():
    duration = 0.8
    probabilities = [
        float(reception_probability_with_overhead(40, 4, t, 3.0))
        for t in (0.1, 0.2, 0.4, 0.8, 1.6)
    ]
    assert all(b > a for a, b in zip(probabilities, probabilities[1:]))
    snrs = [0.5, 1.0, 2.0, 4.0, 8.0]
    by_snr = [
        float(reception_probability_with_overhead(40, 4, duration, snr))
        for snr in snrs
    ]
    assert all(b > a for a, b in zip(by_snr, by_snr[1:]))
    gaps = [
        calibrated_gap(
            np.full((28, 2), 0.02),
            np.full((28, 2), 2.5),
            np.full((28, 2), 3.0),
            bits,
            merge_deviation=0.0,
        )
        for bits in range(2, 9)
    ]
    assert all(b < a for a, b in zip(gaps, gaps[1:]))
    more_merged = [
        calibrated_gap(
            np.full((28, 2), 0.02),
            np.full((28, 2), 2.5),
            np.full((28, 2), 3.0),
            4,
            merge_deviation=m,
        )
        for m in (0.0, 0.1, 0.5, 1.0)
    ]
    assert all(b > a for a, b in zip(more_merged, more_merged[1:]))


def test_monotonicity_of_score_and_duration_with_budget():
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    cfg = SchedulerConfig()
    partition = [(tuple(range(8)),)]
    scores = []
    for budget in BUDGETS:
        result = schedule(
            data,
            snr,
            budget,
            partition,
            config=cfg,
            widths=(4,),
            allow_merge=False,
        )
        group = result.groups[0]
        assert group.duration == pytest.approx(budget, rel=1e-12)
        scores.append(result.score)
    assert all(b <= a for a, b in zip(scores, scores[1:]))
    assert scores[-1] < scores[0]
    # Water-filling gives a single active group more time as B grows.
    durations = [
        waterfill_duration(
            [(0,)],
            [(-2.0,)],
            [24],
            [4],
            snr[:1],
            budget,
            config=cfg,
        )[0]
        for budget in (0.25, 0.5, 1.0)
    ]
    assert all(b > a for a, b in zip(durations, durations[1:]))


# ---------------------------------------------------------------------------
# End-to-end demo test
# ---------------------------------------------------------------------------


def test_demo_end_to_end():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "demo.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    output = completed.stdout
    assert "Synthetic Edge-RAG demo" in output
    assert "KVCast" in output
    assert "Single-Group 8-bit Mcast" in output
    assert "8-bit Unicast" in output
    for budget in BUDGETS:
        assert f"Delay budget B = {budget:.2f} s" in output
    assert "CHECK duration budgets sum to B for every shown design: PASS" in output
    assert "merges/grp counts removed positions per group" in output
