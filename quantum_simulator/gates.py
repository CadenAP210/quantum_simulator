"""Common quantum gates as NumPy matrices.

Multi-qubit gates are written in the basis ``|q0 q1 ...>`` where ``q0`` is the
first qubit passed when the gate is applied (the control, for controlled
gates).
"""

import numpy as np

# --- Single-qubit gates -----------------------------------------------------

I = np.eye(2, dtype=complex)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def Rx(theta):
    """Rotation by ``theta`` about the X axis."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def Ry(theta):
    """Rotation by ``theta`` about the Y axis."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def Rz(theta):
    """Rotation by ``theta`` about the Z axis."""
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex
    )


def phase(phi):
    """Phase gate ``diag(1, e^{i phi})``."""
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)


def U(theta, phi, gamma):
    """General single-qubit unitary (the ``U3`` gate)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [
            [c, -np.exp(1j * gamma) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + gamma)) * c],
        ],
        dtype=complex,
    )


# --- Controlled gates --------------------------------------------------------


def controlled(gate):
    """Add one control qubit (the most significant) to any gate."""
    gate = np.asarray(gate, dtype=complex)
    d = gate.shape[0]
    out = np.eye(2 * d, dtype=complex)
    out[d:, d:] = gate
    return out


def controlled_U(U):
    """Controlled version of a single-qubit gate ``U``."""
    return controlled(U)


# --- Two-qubit gates ---------------------------------------------------------

CNOT = controlled(X)
CZ = controlled(Z)
SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)

# --- Three-qubit gates -------------------------------------------------------

CCX = controlled(CNOT)  # Toffoli
TOFFOLI = CCX
