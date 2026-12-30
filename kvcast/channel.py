"""Wireless multicast rate and block-fading reception model (Sections III-C, V-A).

Section III-C compares the Shannon achievable rate ``W log2(1 + gamma_u)`` with
the packet length to obtain the required spectral efficiency and the reception
probability. Section V-A adds the quantizer-parameter overhead.

All rates are in bit/s/Hz, durations in seconds, bandwidths in Hz and mean
SNRs in linear scale. A packet holds one key and one value per retained
representative, each of ``head_dim`` entries, and also carries a 16-bit
minimum and step for every key channel and value vector.
"""

from __future__ import annotations

import numpy as np

LAYERS = 28
KV_HEADS = 2
HEAD_DIM = 128
PARAM_BITS = 16
BANDWIDTH_HZ = 29.36e6
MAX_RATE = 60.0


def _validate_packet(kept_positions, bits, layers, heads, dim, param_bits):
    if kept_positions <= 0 or layers <= 0 or heads <= 0 or dim <= 0:
        raise ValueError("layout dimensions and kept positions must be positive")
    if bits <= 0 or param_bits < 0:
        raise ValueError("bit widths must be positive and parameter bits nonnegative")


def spectral_efficiency(
    representatives,
    bits,
    duration,
    *,
    bandwidth_hz=BANDWIDTH_HZ,
):
    r"""Physical-bandwidth multicast spectral efficiency, Eq. (4).

    .. math::
        r_g = \frac{2 d n_g b_g}{W T_g}.

    ``representatives`` is :math:`n_g`, the total number of retained
    representatives over all layers and KV heads. This expression omits the
    quantizer-parameter overhead; see :func:`reception_probability_with_overhead`.
    """
    reps = np.asarray(representatives, dtype=float)
    durations = np.asarray(duration, dtype=float)
    if np.any(reps <= 0) or np.any(durations <= 0):
        raise ValueError("representatives and duration must be positive")
    return 2.0 * HEAD_DIM * reps * bits / (bandwidth_hz * durations)


def total_packet_bits(
    kept_positions,
    bits,
    *,
    layers=LAYERS,
    heads=KV_HEADS,
    dim=HEAD_DIM,
    param_bits=PARAM_BITS,
):
    r"""Full packet length including quantizer parameters.

    Quantized entries contribute :math:`2LH m d b` bits, where ``m`` is the
    number of kept positions per layer and head. Every key channel and every
    retained value vector also stores a minimum and a step of ``param_bits``
    bits each: :math:`2LH(md+dm)` parameter bits. Their sum equals
    :math:`2LH\,[m(db+\iota)+d\iota]`.
    """
    _validate_packet(kept_positions, bits, layers, heads, dim, param_bits)
    entries = 2 * layers * heads * kept_positions * dim * bits
    parameters = 2 * layers * heads * (dim + kept_positions) * param_bits
    return entries + parameters


def reception_probability(rate, mean_snr):
    r"""Analytical block-fading reception probability without overhead, Eq. (5).

    .. math::
        p_u(T_g) = \exp\!\left[-\frac{2^{r_g}-1}{\bar\gamma_u}\right].

    ``rate`` is the spectral efficiency in bit/s/Hz and ``mean_snr`` is the
    linear mean received SNR. Rates above 60 bit/s/Hz are numerically
    indistinguishable from zero reception probability and return zero.
    """
    raw_snr = np.asarray(mean_snr, dtype=float)
    raw_rate = np.asarray(rate, dtype=float)
    if np.any(raw_snr <= 0):
        raise ValueError("mean SNR must be positive")
    if np.any(raw_rate < 0):
        raise ValueError("rate must be nonnegative")
    r, snr = np.broadcast_arrays(raw_rate, raw_snr)
    safe = np.minimum(r, MAX_RATE)
    value = np.exp(-np.expm1(np.log(2.0) * safe) / snr)
    return np.where(r > MAX_RATE, 0.0, value)


def reception_probability_with_overhead(
    kept_positions,
    bits,
    duration,
    mean_snr,
    *,
    layers=LAYERS,
    heads=KV_HEADS,
    dim=HEAD_DIM,
    param_bits=PARAM_BITS,
    bandwidth_hz=BANDWIDTH_HZ,
):
    r"""Reception probability with quantizer-parameter overhead, Eq. (28).

    .. math::
        p_{u,m} = \exp\!\left[-\frac{2^{2LH[m(db+\iota)+d\iota]/(WT_g)}-1}
        {\bar\gamma_u}\right].

    The exponent uses the full packet length of :func:`total_packet_bits`.
    """
    durations = np.asarray(duration, dtype=float)
    if np.any(durations <= 0):
        raise ValueError("duration must be positive")
    nbits = total_packet_bits(
        kept_positions,
        bits,
        layers=layers,
        heads=heads,
        dim=dim,
        param_bits=param_bits,
    )
    rate = nbits / (bandwidth_hz * durations)
    return reception_probability(rate, mean_snr)


def packet_rate(
    kept_positions,
    bits,
    duration,
    *,
    layers=LAYERS,
    heads=KV_HEADS,
    dim=HEAD_DIM,
    param_bits=PARAM_BITS,
    bandwidth_hz=BANDWIDTH_HZ,
):
    """Spectral efficiency of the full packet (entries plus parameters)."""
    durations = np.asarray(duration, dtype=float)
    if np.any(durations <= 0):
        raise ValueError("duration must be positive")
    nbits = total_packet_bits(
        kept_positions,
        bits,
        layers=layers,
        heads=heads,
        dim=dim,
        param_bits=param_bits,
    )
    return nbits / (bandwidth_hz * durations)


def parse_widths(widths):
    """Validate and freeze a nonempty set of positive integer bit widths."""
    values = tuple(int(b) for b in widths)
    if not values or any(b <= 0 for b in values) or len(set(values)) != len(values):
        raise ValueError("widths must be distinct positive integers")
    return values


