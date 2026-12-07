"""Wall-angle sliding-window diversification and exact Decimal largest-remainder quota mixing."""

from boulder_gym_rank.wall_angle_div_mix.contracts import (
    CANONICAL_WALL_ANGLES,
    AngleQuotaAllocation,
    AngleQuotaSpec,
    DiversifiedRouteEntry,
    WallAngleDivMixCandidate,
    WallAngleMixResult,
)
from boulder_gym_rank.wall_angle_div_mix.service import (
    WallAngleDivMixService,
    allocate_angle_quotas_decimal,
)

__all__ = [
    "AngleQuotaAllocation",
    "AngleQuotaSpec",
    "CANONICAL_WALL_ANGLES",
    "DiversifiedRouteEntry",
    "WallAngleDivMixCandidate",
    "WallAngleDivMixService",
    "WallAngleMixResult",
    "allocate_angle_quotas_decimal",
]
