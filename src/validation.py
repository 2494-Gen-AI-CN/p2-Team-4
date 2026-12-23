"""Shared Person 2 validation for checkpoint numbers and frozen policy metadata."""

import math
from types import MappingProxyType
from typing import Mapping

# JsonPlus/MessagePack supports unsigned 64-bit nonnegative integers. Do not
# convert larger integers to float: that would silently lose monetary precision.
MAX_CHECKPOINT_INTEGER = (1 << 64) - 1


def valid_claim_number(value: object) -> bool:
    if type(value) is int:
        return 0 <= value <= MAX_CHECKPOINT_INTEGER
    return type(value) is float and math.isfinite(value) and value >= 0


# ID/category metadata from the agreed data/policies.json corpus. No policy text
# is inferred here. Unknown future IDs still need trusted retrieval provenance.
POLICY_CATEGORIES: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(("POL-001", "POL-015"), "meal"),
        **dict.fromkeys(("POL-002", "POL-016"), "hotel"),
        **dict.fromkeys(("POL-008", "POL-009", "POL-010"), "transport"),
        **dict.fromkeys(("POL-005",), "prohibited"),
        **dict.fromkeys(
            ("POL-006", "POL-007", "POL-018", "POL-019", "POL-020", "POL-024"),
            "approval",
        ),
        **dict.fromkeys(
            (
                "POL-003",
                "POL-004",
                "POL-011",
                "POL-012",
                "POL-013",
                "POL-014",
                "POL-017",
                "POL-021",
                "POL-022",
                "POL-023",
            ),
            "general",
        ),
    }
)
