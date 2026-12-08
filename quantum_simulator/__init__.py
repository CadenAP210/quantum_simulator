"""A small state-vector quantum computer simulator written with NumPy."""

from . import algorithms, codes, gates, noise, qml, simulator, stabilizer, surface
from .circuits import Circuit
from .stabilizer import Tableau
from .simulator import (
    apply_gate,
    apply_multi_qubit_gate,
    apply_two_qubit_gate,
    basis_state,
    measure_all,
    measure_qubit,
    probabilities,
    zero_state,
)

__version__ = "0.1.0"

__all__ = [
    "Circuit",
    "Tableau",
    "algorithms",
    "codes",
    "apply_gate",
    "apply_multi_qubit_gate",
    "apply_two_qubit_gate",
    "basis_state",
    "gates",
    "measure_all",
    "measure_qubit",
    "noise",
    "probabilities",
    "qml",
    "simulator",
    "stabilizer",
    "surface",
    "zero_state",
]
