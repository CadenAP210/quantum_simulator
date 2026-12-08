import itertools

import numpy as np
import pytest

from quantum_simulator import codes, gates, noise


def test_pauli_bookkeeping():
    assert codes.commutes("XX", "ZZ") and not codes.commutes("XI", "ZI")
    assert codes.multiply("XZ", "YZ") == "ZI"
    assert codes.weight("IXYI") == 2


@pytest.mark.parametrize("make,kind", [(codes.bit_flip_code, "bit_flip"), (codes.phase_flip_code, "phase_flip")])
def test_three_qubit_codes_match_3p2_minus_2p3(make, kind):
    c = make()
    assert c.failure_counts(kind).tolist() == [0, 0, 3, 1]
    for p in (0.01, 0.1, 0.3):
        assert abs(c.exact_logical_error_rate(p, kind) - (3 * p**2 - 2 * p**3)) < 1e-15


def test_bit_flip_code_is_blind_to_phase_errors():
    c = codes.bit_flip_code()
    assert c.run(0.6, 0.8, error="ZII") < 1 - 1e-9


@pytest.mark.parametrize("make", [codes.shor_code, codes.steane_code])
def test_corrects_every_single_qubit_pauli(make):
    c = make()
    rng = np.random.default_rng(0)
    for q in range(c.n):
        for P in "XYZ":
            e = "".join(P if i == q else "I" for i in range(c.n))
            assert c.run(0.6, 0.8j, error=e, rng=rng) > 1 - 1e-12


@pytest.mark.parametrize("make", [codes.shor_code, codes.steane_code])
def test_corrects_arbitrary_single_qubit_rotations(make):
    """Syndrome measurement collapses a continuous error onto a Pauli, which the decoder then fixes."""
    c = make()
    rng = np.random.default_rng(1)
    for q in range(c.n):
        U = gates.U(*rng.uniform(0, 2 * np.pi, 3))
        assert c.run(rng.normal() + 1j, rng.normal(), unitary=(q, U), rng=rng) > 1 - 1e-12


def test_steane_circuit_failures_match_bookkeeping_for_all_weight_two_errors():
    c = codes.steane_code()
    rng = np.random.default_rng(2)
    fails = 0
    for qs in itertools.combinations(range(c.n), 2):
        for ls in itertools.product("XYZ", repeat=2):
            e = ["I"] * c.n
            for q, l in zip(qs, ls):
                e[q] = l
            e = "".join(e)
            quantum = c.run(0.3 + 0.4j, 0.86, error=e, rng=rng) < 1 - 1e-9
            assert quantum == c.fails(e)
            fails += quantum
    assert fails == c.failure_counts()[2] == 147


def test_shor_is_degenerate():
    """Z on two qubits of the same block is a stabilizer: harmless, though it is weight 2."""
    c = codes.shor_code()
    assert not any(c.syndrome("ZZIIIIIII")) and not c.is_logical_error("ZZIIIIIII")
    A = c.failure_counts()
    assert A[0] == A[1] == 0 and A[2] == 117


def test_logical_states():
    c = codes.steane_code()
    zero = c.logical_zero()
    for s in c.stabilizers + [c.logical_z]:
        assert np.allclose(noise.apply_pauli_string(zero, s), zero)
    one = c.encode(0, 1)
    assert np.allclose(noise.apply_pauli_string(one, c.logical_z), -one)


def test_monte_carlo_agrees_with_exact_rate():
    c = codes.steane_code()
    rng = np.random.default_rng(3)
    p, shots = 0.1, 3000
    exact = c.exact_logical_error_rate(p)
    est = c.monte_carlo(p, shots, rng=rng)
    assert abs(est - exact) < 4 * np.sqrt(exact * (1 - exact) / shots)


def test_noise_sampling():
    rng = np.random.default_rng(4)
    s = noise.sample_paulis(10000, 0.3, "bit_flip", rng)
    assert set(s) <= {"I", "X"} and abs(s.count("X") / 10000 - 0.3) < 0.02
    assert noise.pauli_probability("XIZ", 0.3) == pytest.approx(0.1 * 0.1 * 0.7)
    assert noise.pauli_probability("XIZ", 0.3, "bit_flip") == 0
