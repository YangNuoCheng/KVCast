# KVCast: An Efficient Attention-Aware KV Cache Multicast Communication Design

Nuocheng Yang, Yongjeong Oh, Zihan Chen, Sihua Wang, Jihong Park, Changchuan Yin, and Tony Q. S. Quek

**Core Reference Release**: a compact NumPy implementation of the core multicast scheduling components in Sections III and V of the paper, with a reproducible synthetic Edge-RAG demo and unit tests. It runs on CPU with only NumPy and needs no GPU, pretrained weights or downloaded dataset.

## Overview

KVCast is an attention-aware KV cache multicast framework for edge retrieval-augmented generation (Edge-RAG). In an Edge-RAG service round, a base station (BS) reuses the precomputed key-value (KV) cache of the retrieved document chunks and delivers it to multiple users. Users have overlapping retrievals and heterogeneous channels. KVCast jointly selects the user grouping, the KV records to merge, the bit width of each multicast group, and the transmission duration of every group under one round-delay budget.

**Channel model (Section III-C).** The BS serves each group g at full transmit power P_max over bandwidth W. Under block Rayleigh fading, the instantaneous SNR gamma_u of user u is exponentially distributed with mean bar-gamma_u, and the Shannon achievable rate is `W log2(1 + gamma_u)` bit/s. User u receives the packet of `2 d n_g b_g` bits within duration T_g if and only if `W T_g log2(1 + gamma_u) >= 2 d n_g b_g`. This gives the required spectral efficiency `r_g = 2 d n_g b_g / (W T_g)`, Eq. (4), the equivalent SNR condition `gamma_u >= 2^{r_g} - 1`, and the reception probability `p_u(T_g) = exp[-(2^{r_g} - 1) / bar-gamma_u]`, Eq. (5).

**Optimization problem (Sections III-D and IV-B).** The problem has four sets of decision variables: the grouping indicators `{pi_{u,g}}`, the merging indicators `{I_{j,c}}`, the bit widths `{b_g}` and the transmission durations `{T_g}`. The indicators `{pi_{u,g}}` uniquely determine the group set, and `{I_{j,c}}` uniquely determine the merge partitions. Problem (7) minimizes the average expected answer-loss gap `(1/U) sum_u E[l_u - l_u*]`, where `l_u` is the answer loss of Eq. (6) and `l_u*` is the loss when the full-precision cache is received completely. The constraints assign each user to one group and each retrieved record of a group to one cluster, and keep the total duration within the delay budget B. Since the answer tokens do not exist before transmission, Section IV-B replaces the gap by its per-user upper bound Phi_u, Eq. (20), and Problem (21) minimizes `sum_u Phi_u` over the same variables and constraints.

The scheduler does not observe answer tokens before transmission. It uses a calibrated question-row attention proxy:

1. compute the pair deviation chi_{u,t} from the question-row query and precomputed chunk keys,
2. score the calibrated gap Gamma_{u} between a received packet and a lost packet,
3. greedily merge adjacent record pairs whose summed deviation is below the adaptive threshold tau_m(b_g), for every candidate bit width, and keep the width minimizing the group proxy score,
4. allocate transmission durations by water-filling over the active groups, alternating merging/width selection with duration updates for three rounds, and
5. score candidate partitions and select the one with the smallest proxy score, preferring fewer groups and then the earlier candidate on exact ties.

The physical model uses the paper's 28-layer, 2-KV-head, 128-dimensional-head layout, 29.36 MHz bandwidth and 16-bit quantizer parameters by default. KVCast packets include the quantizer-parameter overhead. The two fixed 8-bit baselines in the demo omit that overhead, matching the paper's simulation setup.

## Release Scope & Roadmap

**Included now**

- [x] Required multicast spectral efficiency over the physical bandwidth, Eq. (4)
- [x] Analytical block-fading reception probability without overhead, Eq. (5)
- [x] Packet-length accounting with quantizer parameters and reception probability with overhead, Eq. (28)
- [x] Pair deviation from question-row attention, Eq. (26)
- [x] Calibrated received-minus-lost gap with the paper's default constants and sensitivity tables, Eq. (27)
- [x] Adaptive merging threshold, Eq. (29), greedy ordered-pair merging and bit-width selection, Eq. (30)
- [x] Alternate candidate evaluation and partition selection, Eqs. (32)–(33) and Algorithm 1
- [x] Water-filling duration allocation over an 800-point grid with 200 bisection steps, Eqs. (35)–(38)
- [x] Deterministic synthetic Edge-RAG demo for eight users and two SNR clusters
- [x] Unit tests for formula identities, budget conservation, tie rules, monotonicity and the demo

**After paper acceptance**

- [ ] Full Qwen2.5-1.5B-Instruct and SQuAD-dev answer-loss evaluation, including all baselines, ablations and channel sweeps
- [ ] Calibration data and scripts that refit the proxy constants from held-out passages
- [ ] MATLAB plotting scripts for the paper figures

This release is a reference implementation with synthetic inputs. Its demo reports calibrated proxy scores and does not reproduce the paper's measured answer losses.

## Paper-to-Code Map

| Paper | Content | Code |
|---|---|---|
| Section III-C, Eq. (4) | Required spectral efficiency r_g = 2 d n_g b_g / (W T_g), from the Shannon achievable rate W log2(1 + gamma_u) | `spectral_efficiency` in `kvcast/channel.py` |
| Section III-C, Eq. (5) | Reception probability p_u(T_g) under block Rayleigh fading, without packet overhead | `reception_probability` in `kvcast/channel.py` |
| Section III-D, Eq. (7) | Expected answer-loss gap E[l_u - l_u*] minimized over {pi_{u,g}}, {I_{j,c}}, {b_g}, {T_g} | Problem definition; `schedule` in `kvcast/scheduler.py` returns the four decisions using the proxy score |
| Section IV-B, Eqs. (20)–(21) | Per-user upper bound Phi_u on the loss gap and the reformulated problem over the same variables | Analysis only; the scheduler uses the calibrated proxy of Section V |
| Section V-A, Eq. (26) | Adjacent-pair question-row deviation chi_{u,t} | `pair_deviation` in `kvcast/proxy.py` |
| Section V-A, Eq. (27) | Calibrated gap Gamma_u, including the quantizer, merge and erasure terms | `calibrated_gap`, `Calibration` in `kvcast/proxy.py` |
| Section V-A, Eq. (28) | Full packet bits and reception probability with quantizer-parameter overhead | `total_packet_bits`, `packet_rate`, `reception_probability_with_overhead` in `kvcast/channel.py` |
| Section V-A, Eq. (29) | Adaptive merge threshold tau_m(b_g) | `merge_threshold` in `kvcast/proxy.py` |
| Section V-A, Eq. (30) | Greedy pair merging and bit-width selection | `_select_at_width`, `_choose_group` in `kvcast/scheduler.py`, called by `schedule` |
| Section V-B, Eqs. (32)–(33) | Partition proxy score and partition selection with tie rules | `schedule`, `_select_candidate_index` in `kvcast/scheduler.py` |
| Section V-C, Eqs. (35)–(38) | Stationary condition, marginal decrease, grid duration and budget fill | `waterfill_duration`, `_group_slope`, `_grid_duration` in `kvcast/scheduler.py` |
| Section V-D, Algorithm 1 | Alternating merging/width selection and duration allocation; final design and return | `schedule`, `_evaluate_partition` in `kvcast/scheduler.py` |

The core data container `RoundData` holds the retrieval mask, full-precision chunk keys and values, question-row attention weights and precomputed pair deviations. `RoundData.from_kv` evaluates the pair deviations from the score-domain question query.

## Quickstart

```bash
git clone https://github.com/YangNuoCheng/KVCast.git
cd KVCast
pip install -r requirements.txt
pip install pytest
python demo.py
pytest
```

Both Python commands exit with code 0. The demo takes only NumPy at runtime; `pytest` is used only for the test suite.

### What `python demo.py` prints

The script builds deterministic synthetic chunk KV tensors for eight users. Users 0-3 form a 15 dB cluster and users 4-7 form a 0 dB cluster. Each user retrieves five or six chunks out of ten; both clusters retrieve shared chunks 4 and 5, so the retrieval sets overlap within and across clusters.

For each delay budget B in {0.5, 0.75, 1.0, 1.5, 2.0} s, the table compares:

- **KVCast**: adaptive grouping, adaptive bit width in {2,...,8}, greedy pair merging, water-filling durations and parameter overhead.
- **Single-Group 8-bit Mcast**: all users in one group, 8-bit quantization, no merging, one group using the whole budget, no parameter overhead.
- **8-bit Unicast**: one 8-bit group per user, no merging, water-filling durations across the eight groups, no parameter overhead.

Columns report the selected user groups (consecutive user indices compressed as ranges), bit width per group, merged-pair count per group, duration per group in seconds, and the sum of group proxy scores. Lower proxy score is better. The score is the sum over groups and members of p_{u,m} Gamma_u from Eqs. (27) and (32); for the baselines, Gamma_u uses the same calibrated formula with eight-bit quantization, no merged-pair deviation and zero parameter-bit overhead. Each merged pair removes one kept position per layer and KV head.

### Synthetic demo inputs

All values printed by the demo come from its deterministic synthetic generator and are fixed by `SEED = 2026`. The synthetic key and value tensors have 28 layers, 2 KV heads, 128 head dimensions and 80 token positions. Each chunk has eight positions with a shared prototype and token-level jitter; selected adjacent pairs have smaller jitter. Each user's question query mixes the prototypes of its retrieved chunks, and its question-row weights are the softmax scores over its retrieved positions multiplied by a retained-attention share between 0.62 and 0.88. These construction choices are demo defaults, not paper parameters or measurements.

### Main parameters

- **From the paper's simulation setup:** Qwen2.5-1.5B-Instruct layout with 28 layers, 2 KV heads and head dimension 128; bandwidth W = 29.36 MHz; bit widths 2-8; 16-bit quantizer parameters; default calibrated constants theta_e = 22.52, theta_q = 2.27e-3 and theta_m = 0.669; per-layer sensitivity tables in `kvcast/proxy.py`; 800 grid points, 200 bisection steps, three alternating rounds, minimum duration 1e-6 s and silent gate 1e-5 s.
- **Demo defaults:** chunk count, token positions, retrieval sets, SNR cluster values (15 dB and 0 dB, reported in the paper's split-channel setup), query scale, prototype jitter, value scale and retained-attention share. These are set at the top of `demo.py`.
- **Equation details:** `Calibration` stores the three scalar constants and the two 28-by-2 sensitivity tables. A custom calibration can be passed to any proxy or scheduling function. The spectral-efficiency expression uses n_g as the total number of representatives over all layers and KV heads; `total_packet_bits` expands that count from kept positions per layer and head.

### Implementation notes

- The score-domain question query passed to `pair_deviation` already includes the 1/sqrt(d) factor, so the remaining contraction is a plain dot product. Equivalently, the paper's unscaled query with its 1/sqrt(d) term gives the same values.
- `calibrated_gap` accepts the total merged-pair deviation for a user. When a group has merged pairs M_g, this is the sum of chi_{u,t} over t in M_g; it is zero before any merge.
- Merge candidates are the adjacent pairs of positions (2t, 2t+1) whose two positions are retrieved by the same nonempty subset of the group's members. Pairs are sorted by the ascending sum of member deviations, with the original sequence order kept for equal sums. A pair is merged only when its summed deviation is strictly below the threshold, and the first failing pair ends merging for that group and bit width.
- Width selection minimizes the group proxy score over all widths and takes the largest width among exact ties. Partition selection minimizes Eq. (32), takes fewer groups among exact score ties, and then takes the earlier candidate in the supplied list.
- Duration allocation gives every inactive group the minimum duration of 1e-6 s, evaluates active-group marginal decreases on the fixed 800-point grid from 1e-6 s to B, and bisects the multiplier in [1e-18, 1e18] for 200 iterations at the geometric midpoint. If no group is active, all groups keep the minimum duration as stated in Section V-C; otherwise Eq. (38) fills the remaining budget so the durations sum to B.
- The demo reports proxy scores only. It does not run a language model or compute the answer loss of Eq. (6) or the loss gap of Eq. (7).

## Repository Layout

```text
kvcast/
  __init__.py     public exports
  channel.py      spectral efficiency, packet bits, reception probabilities
  proxy.py        pair deviation, calibrated gap, merge threshold, calibration
  scheduler.py    RoundData, greedy merging, width selection, water-filling, Algorithm 1
demo.py           synthetic Edge-RAG demo
tests/test_kvcast.py  formula, tie, monotonicity, budget and end-to-end tests
```

## Citation

The entry below is for the 2026 preprint; venue details will be updated after publication.

```bibtex
@article{yang2026kvcast,
  title   = {KVCast: An Efficient Attention-Aware KV Cache Multicast Communication Design},
  author  = {Yang, Nuocheng and Oh, Yongjeong and Chen, Zihan and Wang, Sihua and Park, Jihong and Yin, Changchuan and Quek, Tony Q. S.},
  journal = {arXiv / IEEE TMC preprint},
  year    = {2026}
}
```

## Third-Party Acknowledgments

This repository contains no third-party code, weights or data. The full evaluation described in the paper uses Qwen2.5-1.5B-Instruct and SQuAD-dev; obtain them from their official releases under their respective licenses.

## License

Released under the [MIT License](LICENSE).
