"""Core NumPy reference implementation of KVCast (Sections III and V)."""

from .channel import (
    BANDWIDTH_HZ,
    HEAD_DIM,
    KV_HEADS,
    LAYERS,
    PARAM_BITS,
    packet_rate,
    reception_probability,
    reception_probability_with_overhead,
    spectral_efficiency,
    total_packet_bits,
)
from .proxy import (
    Calibration,
    DEFAULT_CALIBRATION,
    calibrated_gap,
    merge_threshold,
    pair_deviation,
)
from .scheduler import (
    GroupDesign,
    PartitionResult,
    RoundData,
    ScheduleResult,
    SchedulerConfig,
    all_partitions,
    restricted_partitions,
    schedule,
    waterfill_duration,
)

__all__ = [
    "BANDWIDTH_HZ",
    "Calibration",
    "DEFAULT_CALIBRATION",
    "GroupDesign",
    "HEAD_DIM",
    "KV_HEADS",
    "LAYERS",
    "PARAM_BITS",
    "PartitionResult",
    "RoundData",
    "ScheduleResult",
    "SchedulerConfig",
    "all_partitions",
    "calibrated_gap",
    "merge_threshold",
    "packet_rate",
    "pair_deviation",
    "reception_probability",
    "reception_probability_with_overhead",
    "restricted_partitions",
    "schedule",
    "spectral_efficiency",
    "total_packet_bits",
    "waterfill_duration",
]
