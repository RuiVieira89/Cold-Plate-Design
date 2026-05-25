"""Tolerance definitions for cold-plate pipeline features."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerance:
    plus: float
    minus: float

    @property
    def worst_case_outward(self) -> float:
        return self.plus


def get_tolerance(feature_kind: str) -> Tolerance:  # noqa: ARG001
    """Return ±0.1 mm tolerance for any feature kind."""
    return Tolerance(plus=0.1, minus=0.1)
