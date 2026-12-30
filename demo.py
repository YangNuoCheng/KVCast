"""Reproducible synthetic Edge-RAG demo for the KVCast reference scheduler.

The script needs only NumPy. It builds deterministic synthetic QKV tensors for
eight users in two channel clusters, evaluates the cached KV records with the
question-row proxy, and compares KVCast with two fixed 8-bit baselines over
five delay budgets. The tensors are synthetic; the printed proxy scores are
not paper benchmark results.

Run:
    python3 demo.py
"""

from __future__ import annotations

import numpy as np

from kvcast import (
    Calibration,
    RoundData,
    SchedulerConfig,
    restricted_partitions,
    schedule,
)

SEED = 2026
NUM_USERS = 8
CLUSTERS = ((0, 1, 2, 3), (4, 5, 6, 7))
SNR_DB = (15.0, 15.0, 15.0, 15.0, 0.0, 0.0, 0.0, 0.0)
BUDGETS = (0.5, 0.75, 1.0, 1.5, 2.0)
WIDTHS = (2, 3, 4, 5, 6, 7, 8)

NUM_CHUNKS = 10
TOKENS_PER_CHUNK = 8
LAYERS = 28
KV_HEADS = 2
HEAD_DIM = 128

# Chunk indices retrieved by each user. The two clusters share chunks 4 and 5.
RETRIEVED_CHUNKS = (
    (0, 1, 2, 3, 4),
    (0, 1, 2, 3, 5),
    (0, 1, 2, 4, 5),
    (0, 1, 2, 3, 4, 5),
    (4, 5, 6, 7, 8),
    (4, 5, 6, 7, 9),
    (4, 5, 6, 8, 9),
    (4, 5, 6, 7, 8, 9),
)

# Query scale and local jitter shape the synthetic question-row attention and
# the distances between adjacent keys. These are demo defaults, not paper
# parameters.
QUERY_SCALE = 0.62
CHUNK_JITTER = 0.42
WITHIN_PAIR_JITTER = (0.60, 0.60, 0.10, 0.10, 0.45, 0.45, 0.20, 0.20)
VALUE_SCALE = 0.62


def make_synthetic_round(seed: int = SEED):
    """Build deterministic synthetic chunk KV cache and question-row features.

    Each chunk has eight token positions. Keys and values of a chunk share a
    per-(layer, head) prototype with small token-level jitter; some adjacent
    pairs have much smaller jitter than others. Each user's score-domain
    question query mixes the prototypes of the chunks it retrieves, and its
    question-row weights are the softmax scores on its retrieved positions.
    The user-to-position retrieval mask and all attention values come from
    this synthetic construction.
    """
    rng = np.random.default_rng(seed)
    positions = NUM_CHUNKS * TOKENS_PER_CHUNK
    shape = (LAYERS, KV_HEADS)

    key_proto = rng.normal(0.0, 1.0, size=shape + (NUM_CHUNKS, HEAD_DIM))
    value_proto = VALUE_SCALE * rng.normal(
        0.0, 1.0, size=shape + (NUM_CHUNKS, HEAD_DIM)
    )
    key_token_noise = rng.normal(
        0.0, CHUNK_JITTER, size=shape + (NUM_CHUNKS, TOKENS_PER_CHUNK, HEAD_DIM)
    )
    value_token_noise = rng.normal(
        0.0, CHUNK_JITTER, size=shape + (NUM_CHUNKS, TOKENS_PER_CHUNK, HEAD_DIM)
    )
    jitter = np.asarray(WITHIN_PAIR_JITTER)[None, None, None, :, None]
    keys = key_proto[:, :, :, None, :] + jitter * key_token_noise
    values = value_proto[:, :, :, None, :] + jitter * value_token_noise
    keys = keys.reshape(LAYERS, KV_HEADS, positions, HEAD_DIM)
    values = values.reshape(LAYERS, KV_HEADS, positions, HEAD_DIM)

    retrieved = np.zeros((NUM_USERS, positions), dtype=bool)
    question_queries = np.zeros((NUM_USERS, LAYERS, KV_HEADS, HEAD_DIM))
    question_weights = np.zeros((NUM_USERS, LAYERS, KV_HEADS, positions))
    for user, chunks in enumerate(RETRIEVED_CHUNKS):
        for chunk in chunks:
            start = chunk * TOKENS_PER_CHUNK
            retrieved[user, start : start + TOKENS_PER_CHUNK] = True
        for layer in range(LAYERS):
            for head in range(KV_HEADS):
                relevance = rng.uniform(0.15, 1.0, size=NUM_CHUNKS)
                relevance[list(chunks)] *= 1.0
                relevance[list(set(range(NUM_CHUNKS)) - set(chunks))] = 0.0
                direction = np.einsum(
                    "c,cd->d", relevance, key_proto[layer, head]
                )
                direction += 0.35 * rng.normal(size=HEAD_DIM)
                direction /= np.linalg.norm(direction)
                query = QUERY_SCALE * direction
                question_queries[user, layer, head] = query
                user_positions = retrieved[user]
                scores = keys[layer, head, user_positions] @ query
                token_bias = 0.08 * rng.normal(size=scores.size)
                logits = scores + token_bias
                logits -= logits.max()
                weights = np.exp(logits)
                weights /= weights.sum()
                # Part of the full prompt attention stays on the local question
                # records, which are not part of the transmitted chunk cache.
                retrieved_share = 0.62 + 0.26 * rng.random()
                question_weights[user, layer, head, user_positions] = (
                    retrieved_share * weights
                )
    return RoundData.from_kv(
        retrieved, keys, values, question_queries, question_weights
    )


def linear_snr(snr_db):
    return 10.0 ** (np.asarray(snr_db, dtype=float) / 10.0)


def format_members(members):
    """Compress consecutive user indices, e.g. (0, 1, 2, 3) -> '0-3'."""
    parts = []
    start = previous = members[0]
    for user in members[1:]:
        if user == previous + 1:
            previous = user
            continue
        parts.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = user
    parts.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(parts)


def format_groups(groups):
    return "|".join(format_members(group.members) for group in groups)


def format_table_row(name, result):
    groups = result.groups
    widths = "|".join(str(group.bits) for group in groups)
    merges = "|".join(str(group.num_merges) for group in groups)
    durations = "|".join(f"{group.duration:.3f}" for group in groups)
    return (
        f"{name:<25} {format_groups(groups):<16} {widths:<15} {merges:<15} "
        f"{durations:<56} {result.score:11.4f}"
    )


def main() -> int:
    data = make_synthetic_round()
    snr = linear_snr(SNR_DB)
    calibration = Calibration()
    config = SchedulerConfig(widths=WIDTHS)
    candidates = restricted_partitions(CLUSTERS)

    print("Synthetic Edge-RAG demo (deterministic NumPy tensors; not paper results)")
    print(
        f"users={NUM_USERS}, layers={LAYERS}, kv_heads={KV_HEADS}, "
        f"head_dim={HEAD_DIM}, positions={data.num_positions}"
    )
    print("SNR clusters: users 0-3 at 15 dB, users 4-7 at 0 dB")
    for user, chunks in enumerate(RETRIEVED_CHUNKS):
        print(f"  user {user}: retrieved chunks {list(chunks)}")
    print(f"candidate partitions: {len(candidates)}")

    header = (
        f"{'method':<25} {'groups':<16} {'bits/group':<15} {'merges/grp':<15} "
        f"{'durations [s]':<56} {'proxy score':>11}"
    )
    conservation_ok = True
    for budget in BUDGETS:
        print(f"\nDelay budget B = {budget:.2f} s")
        print(header)
        print("-" * len(header))
        kvcast = schedule(
            data,
            snr,
            budget,
            candidates,
            calibration,
            config,
        )
        multicast = schedule(
            data,
            snr,
            budget,
            [(tuple(range(NUM_USERS)),)],
            calibration,
            config,
            widths=(8,),
            allow_merge=False,
            param_bits=0,
        )
        unicast = schedule(
            data,
            snr,
            budget,
            [tuple((u,) for u in range(NUM_USERS))],
            calibration,
            config,
            widths=(8,),
            allow_merge=False,
            param_bits=0,
        )
        for name, result in (
            ("KVCast", kvcast),
            ("Single-Group 8-bit Mcast", multicast),
            ("8-bit Unicast", unicast),
        ):
            print(format_table_row(name, result))
            total = sum(group.duration for group in result.groups)
            conservation_ok &= bool(np.isclose(total, budget, rtol=0.0, atol=1e-12))
    print("\nProxy score: lower is better; sum of received-minus-lost calibrated gaps.")
    print(
        "KVCast counts quantizer-parameter overhead; the two 8-bit baselines omit it, "
        "as in the paper's simulation setup."
    )
    print(
        "Groups list user indices, with ranges compressed (0-3 means users 0,1,2,3); "
        "merges/grp counts removed positions per group (one pair = one kept position)."
    )
    print(f"CHECK duration budgets sum to B for every shown design: {'PASS' if conservation_ok else 'FAIL'}")
    return 0 if conservation_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
