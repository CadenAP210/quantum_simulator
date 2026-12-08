import numpy as np
import pytest

from quantum_simulator import gates
from quantum_simulator import simulator as sim
from quantum_simulator.stabilizer import Tableau, pauli_matrix_string


def test_starts_in_zero_state():
    t = Tableau(3)
    assert t.stabilizers() == ["+ZII", "+IZI", "+IIZ"]
    for q in range(3):
        assert t.measure(q) == (0, True)


def test_bell_state():
    t = Tableau(2, rng=np.random.default_rng(0)).h(0).cnot(0, 1)
    assert sorted(t.stabilizers()) == ["+XX", "+ZZ"]
    assert t.expectation("ZZ") == 1 and t.expectation("XX") == 1 and t.expectation("YY") == -1
    assert t.expectation("ZI") == 0
    m0, det0 = t.measure(0)
    m1, det1 = t.measure(1)
    assert not det0 and det1 and m0 == m1


def test_pauli_gates_flip_signs():
    t = Tableau(1).x_gate(0)
    assert t.stabilizers() == ["-Z"] and t.measure(0) == (1, True)
    t = Tableau(1).h(0).z_gate(0)
    assert t.stabilizers() == ["-X"]
    t = Tableau(1).h(0).s(0)
    assert t.stabilizers() == ["+Y"]


def test_forced_outcome_and_reset():
    t = Tableau(1).h(0)
    assert t.measure(0, forced=1) == (1, False)
    assert t.measure(0) == (1, True)
    t.reset(0)
    assert t.measure(0) == (0, True)


@pytest.mark.parametrize("seed", range(6))
def test_matches_state_vector_on_random_clifford_circuits(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        n = int(rng.integers(2, 6))
        t = Tableau(n, rng=rng)
        psi = sim.zero_state(n)
        for _ in range(30):
            k = rng.integers(5)
            a = int(rng.integers(n))
            if k == 0:
                t.h(a)
                psi = sim.apply_gate(psi, gates.H, a)
            elif k == 1:
                t.s(a)
                psi = sim.apply_gate(psi, gates.S, a)
            elif k == 2:
                t.y_gate(a)
                psi = sim.apply_gate(psi, gates.Y, a)
            elif k == 3:
                b = int(rng.integers(n - 1))
                b += b >= a
                t.cnot(a, b)
                psi = sim.apply_two_qubit_gate(psi, gates.CNOT, a, b)
            else:
                bits = (np.arange(2**n) >> (n - 1 - a)) & 1
                p1 = float(np.sum(np.abs(psi[bits == 1]) ** 2))
                m, det = t.measure(a)
                assert abs(p1 - (m if det else 0.5)) < 1e-9
                psi = np.where(bits == m, psi, 0)
                psi = psi / np.linalg.norm(psi)
        for s in t.stabilizers():
            assert np.allclose(pauli_matrix_string(sim.apply_gate, s, psi), psi)
        for _ in range(3):
            P = "".join(rng.choice(list("IXYZ"), n))
            e = np.vdot(psi, pauli_matrix_string(sim.apply_gate, "+" + P, psi)).real
            assert abs(e - t.expectation(P)) < 1e-9


def test_scales_past_state_vectors():
    """A 200-qubit GHZ state: impossible as a state vector, instant as a tableau."""
    n = 200
    t = Tableau(n, rng=np.random.default_rng(1)).h(0)
    for q in range(1, n):
        t.cnot(q - 1, q)
    first, det = t.measure(0)
    assert not det
    assert all(t.measure(q) == (first, True) for q in range(1, n))
