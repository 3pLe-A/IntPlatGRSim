# SPDX-License-Identifier: GPL-3.0-or-later
"""Declarative physical assumptions for the Einstein-equation pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

SYMMETRIES = ("static_spherical", "stationary_axisymmetric", "flrw", "bianchi_I", "ltb", "dynamic_spherical")
MATTER = ("vacuum", "perfect_fluid", "maxwell", "scalar_field", "dust")

Number = Union[int, float, str]


@dataclass
class Assumptions:
    """What the user assumes about the spacetime.

    symmetry : static_spherical | stationary_axisymmetric | flrw | bianchi_I | ltb |
               dynamic_spherical (time-dependent: solved numerically by genrel.symbolic.evolve)
    matter   : vacuum | perfect_fluid | maxwell | scalar_field | dust
    cosmological_constant : include a Lambda g_ab term
    k        : FLRW spatial curvature sign (-1, 0, +1)
    w        : barotropic equation of state p = w rho (number, or None for a free symbol)
    density  : static perfect fluid density: "constant" or None (free function rho(r))
    parameters : numerical values for symbols (M, Q, Lambda, rho0, ...) used by codegen
    """

    symmetry: str
    matter: str = "vacuum"
    cosmological_constant: bool = False
    k: int = 0
    w: Optional[Number] = None
    density: Optional[str] = None
    name: str = ""
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.symmetry not in SYMMETRIES:
            raise ValueError(f"unknown symmetry {self.symmetry!r}; choose from {SYMMETRIES}")
        if self.matter not in MATTER:
            raise ValueError(f"unknown matter model {self.matter!r}; choose from {MATTER}")
        if self.k not in (-1, 0, 1):
            raise ValueError("k must be -1, 0 or +1")

    @classmethod
    def from_dict(cls, d: dict) -> "Assumptions":
        return cls(**d)

    @classmethod
    def from_yaml(cls, text_or_path: str) -> "Assumptions":
        import os

        import yaml

        text = open(text_or_path).read() if os.path.exists(text_or_path) else text_or_path
        return cls.from_dict(yaml.safe_load(text))
