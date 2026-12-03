import numpy as np
import pytest

from quantum_simulator import Circuit, algorithms as alg, gates, qml
from quantum_simulator import simulator as sim


# --- Circuit ------------------------------------------------------------------

def test_bell_circuit():
    qc = Circuit(2).h(0).cnot(0, 1)
    assert np.allclose(qc.run(), np.array([1, 0, 0, 1]) / np.sqrt(2))


def test_ghz_circuit():
    qc = Circuit(3).h(0).cnot(0, 1).cnot(1, 2)
    expected = np.zeros(8, dtype=complex)
    expected[[0, 7]] = 1 / np.sqrt(2)
    assert np.allclose(qc.run(), expected)


def test_param_gates_consume_params_in_order():
    qc = Circuit(2)
    qc.ry(0)
    qc.rx(1)
    assert qc.num_params == 2
    out = qc.run(params=[np.pi, np.pi])
    # Ry(pi)|0> = |1>, Rx(pi)|0> = -i|1>
    assert np.allclose(np.abs(out), sim.basis_state("11"))


def test_wrong_param_count_raises():
    qc = Circuit(1).ry(0)
    with pytest.raises(ValueError):
        qc.run(params=[])


def test_out_of_range_qubit_raises():
    with pytest.raises(ValueError):
        Circuit(2).h(2)


# --- Algorithms ---------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_qft_matches_dft(n):
    N = 2**n
    F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / np.sqrt(N)
    for k in range(N):
        assert np.allclose(alg.qft(sim.basis_state(np.binary_repr(k, n)), n), F[:, k])


@pytest.mark.parametrize("seed", range(5))
def test_teleport(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = np.array([a, b]) / np.linalg.norm([a, b])
    initial = np.kron(psi, sim.zero_state(2))
    out = alg.teleport(initial, rng=rng).reshape(4, 2)
    # Qubits 0 and 1 are now in a definite basis state; qubit 2 holds psi.
    q2 = out[np.argmax(np.linalg.norm(out, axis=1))]
    assert np.isclose(abs(np.vdot(psi, q2)), 1)


@pytest.mark.parametrize(
    "f,expected",
    [
        (lambda x: 0, "constant"),
        (lambda x: 1, "constant"),
        (lambda x: x & 1, "balanced"),
        (lambda x: bin(x).count("1") % 2, "balanced"),
    ],
)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_deutsch_jozsa(f, expected, n):
    assert alg.deutsch_jozsa(alg.make_oracle(f, n)) == expected


def test_deutsch_jozsa_original_one_bit_oracle():
    # Balanced oracle f(x) = x is just CNOT.
    assert alg.deutsch_jozsa(gates.CNOT) == "balanced"
    assert alg.deutsch_jozsa(np.eye(4, dtype=complex)) == "constant"


@pytest.mark.parametrize("n,target", [(2, 3), (3, 5), (4, 9)])
def test_grovers_finds_target(n, target):
    counts = alg.grovers(n, target, shots=500, rng=np.random.default_rng(0))
    assert max(counts, key=counts.get) == np.binary_repr(target, n)


# --- QML ----------------------------------------------------------------------

def test_kernel_properties():
    X = np.array([[0.1, 0.5], [-0.3, 0.9], [0.7, -0.2]])
    K = qml.kernel_matrix(X)
    assert np.allclose(np.diag(K), 1)
    assert np.allclose(K, K.T)
    assert np.all(np.linalg.eigvalsh(K) > -1e-10)


def test_expectation_z():
    assert qml.expectation_z(sim.basis_state("01"), 0) == pytest.approx(1)
    assert qml.expectation_z(sim.basis_state("01"), 1) == pytest.approx(-1)
    plus = sim.apply_gate(sim.zero_state(1), gates.H, 0)
    assert qml.expectation_z(plus, 0) == pytest.approx(0)


def test_parameter_shift_matches_finite_difference():
    n, d = 2, 2
    params = np.random.default_rng(0).uniform(0, 2 * np.pi, n * d)

    def cost(p):
        return qml.expectation_z(qml.pqc(p, n, d), 1)

    grad = qml.parameter_shift_gradient(cost, params)
    eps = 1e-6
    fd = np.array([
        (cost(params + eps * e) - cost(params - eps * e)) / (2 * eps)
        for e in np.eye(len(params))
    ])
    assert np.allclose(grad, fd, atol=1e-5)
