import numpy as np
import pytest

from quantum_simulator import gates
from quantum_simulator import simulator as sim


def full_operator(gate, qubits, n):
    """Reference implementation: build the full 2^n x 2^n operator by brute force."""
    k = len(qubits)
    N = 2**n
    op = np.zeros((N, N), dtype=complex)
    for col in range(N):
        bits = [(col >> (n - 1 - q)) & 1 for q in range(n)]
        sub_in = int("".join(str(bits[q]) for q in qubits), 2)
        for sub_out in range(2**k):
            out_bits = list(bits)
            for idx, q in enumerate(qubits):
                out_bits[q] = (sub_out >> (k - 1 - idx)) & 1
            row = int("".join(map(str, out_bits)), 2)
            op[row, col] += gate[sub_out, sub_in]
    return op


def random_state(n, rng):
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def test_zero_state():
    s = sim.zero_state(3)
    assert s.shape == (8,)
    assert s[0] == 1 and np.count_nonzero(s) == 1


def test_basis_state_ordering():
    # Qubit 0 is the most significant bit.
    assert np.argmax(sim.basis_state("100")) == 4


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_single_qubit_gate_matches_reference(n):
    rng = np.random.default_rng(0)
    for target in range(n):
        psi = random_state(n, rng)
        expected = full_operator(gates.H, [target], n) @ psi
        assert np.allclose(sim.apply_gate(psi, gates.H, target, n), expected)


@pytest.mark.parametrize("control,target", [(0, 1), (1, 0), (0, 2), (2, 0), (1, 3), (3, 1)])
def test_two_qubit_gate_any_pair(control, target):
    n = 4
    rng = np.random.default_rng(1)
    psi = random_state(n, rng)
    expected = full_operator(gates.CNOT, [control, target], n) @ psi
    assert np.allclose(sim.apply_two_qubit_gate(psi, gates.CNOT, control, target, n), expected)


def test_cnot_non_adjacent_and_reversed():
    out = sim.apply_two_qubit_gate(sim.basis_state("100"), gates.CNOT, 0, 2, 3)
    assert np.allclose(out, sim.basis_state("101"))
    out = sim.apply_two_qubit_gate(sim.basis_state("01"), gates.CNOT, 1, 0, 2)
    assert np.allclose(out, sim.basis_state("11"))


def test_toffoli():
    out = sim.apply_multi_qubit_gate(sim.basis_state("1101"), gates.CCX, [0, 1, 3])
    assert np.allclose(out, sim.basis_state("1100"))
    out = sim.apply_multi_qubit_gate(sim.basis_state("1001"), gates.CCX, [0, 1, 3])
    assert np.allclose(out, sim.basis_state("1001"))


def test_gates_are_unitary():
    mats = [gates.H, gates.X, gates.Y, gates.Z, gates.S, gates.T, gates.CNOT,
            gates.CZ, gates.SWAP, gates.CCX, gates.Rx(0.3), gates.Ry(1.1),
            gates.Rz(-0.7), gates.U(0.4, 1.2, -0.5)]
    for m in mats:
        assert np.allclose(m.conj().T @ m, np.eye(m.shape[0]))


def test_invalid_qubit_raises():
    with pytest.raises(ValueError):
        sim.apply_gate(sim.zero_state(2), gates.X, 2)
    with pytest.raises(ValueError):
        sim.apply_two_qubit_gate(sim.zero_state(2), gates.CNOT, 1, 1)


def test_measure_all_bell_state():
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    counts = sim.measure_all(bell, 2000, rng=np.random.default_rng(2))
    assert set(counts) == {"00", "11"}
    assert sum(counts.values()) == 2000
    assert abs(counts["00"] - 1000) < 150


def test_measure_qubit_collapses_and_does_not_mutate():
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    original = bell.copy()
    outcome, post = sim.measure_qubit(bell, 0, rng=np.random.default_rng(3))
    assert np.allclose(bell, original)
    expected = sim.basis_state("11" if outcome else "00")
    assert np.allclose(post, expected)


def test_measure_qubit_deterministic():
    for bits in ["010", "101"]:
        outcome, _ = sim.measure_qubit(sim.basis_state(bits), 1)
        assert outcome == int(bits[1])
