"""A small circuit builder on top of the state-vector simulator."""

from . import gates
from . import simulator as sim


class Circuit:
    """An ordered list of gates on ``n`` qubits.

    Gates are recorded when added and applied when :meth:`run` is called.
    Parameterized gates (added with :meth:`add_param_gate`, or with
    ``rx``/``ry``/``rz`` when no angle is given) take their values from the
    ``params`` passed to :meth:`run`, in the order they were added.

    Example::

        qc = Circuit(2)
        qc.h(0)
        qc.cnot(0, 1)
        qc.measure(shots=1000)   # roughly {'00': 500, '11': 500}
    """

    def __init__(self, n):
        self.n = n
        self.ops = []  # list of (gate matrix or callable, qubits, is_param)

    def __len__(self):
        return len(self.ops)

    def __repr__(self):
        return f"Circuit(n={self.n}, gates={len(self.ops)})"

    @property
    def num_params(self):
        """How many parameters :meth:`run` expects."""
        return sum(1 for _, _, is_param in self.ops if is_param)

    def _check(self, qubits):
        for q in qubits:
            if not 0 <= q < self.n:
                raise ValueError(f"Qubit {q} out of range for a {self.n}-qubit circuit")

    def _append(self, gate, qubits, is_param=False):
        self._check(qubits)
        self.ops.append((gate, tuple(qubits), is_param))
        return self  # allow chaining: qc.h(0).cnot(0, 1)

    # --- Generic gate adders -------------------------------------------------

    def add_gate(self, gate_matrix, target):
        """Add a single-qubit gate."""
        return self._append(gate_matrix, [target])

    def add_two_qubit_gate(self, gate_matrix, control, target):
        """Add a two-qubit gate written in the ``|control target>`` basis."""
        return self._append(gate_matrix, [control, target])

    def add_multi_qubit_gate(self, gate_matrix, qubits):
        """Add a gate on any number of qubits."""
        return self._append(gate_matrix, qubits)

    def add_param_gate(self, gate_fn, target):
        """Add a single-qubit gate ``gate_fn(theta)`` whose angle is given at run time."""
        return self._append(gate_fn, [target], is_param=True)

    # --- Named gates ---------------------------------------------------------

    def h(self, target):
        return self.add_gate(gates.H, target)

    def x(self, target):
        return self.add_gate(gates.X, target)

    def y(self, target):
        return self.add_gate(gates.Y, target)

    def z(self, target):
        return self.add_gate(gates.Z, target)

    def s(self, target):
        return self.add_gate(gates.S, target)

    def t(self, target):
        return self.add_gate(gates.T, target)

    def _rotation(self, fn, target, theta):
        if theta is None:
            return self.add_param_gate(fn, target)
        return self.add_gate(fn(theta), target)

    def rx(self, target, theta=None):
        return self._rotation(gates.Rx, target, theta)

    def ry(self, target, theta=None):
        return self._rotation(gates.Ry, target, theta)

    def rz(self, target, theta=None):
        return self._rotation(gates.Rz, target, theta)

    def cnot(self, control, target):
        return self.add_two_qubit_gate(gates.CNOT, control, target)

    cx = cnot

    def cz(self, control, target):
        return self.add_two_qubit_gate(gates.CZ, control, target)

    def swap(self, a, b):
        return self.add_two_qubit_gate(gates.SWAP, a, b)

    def ccx(self, control1, control2, target):
        return self.add_multi_qubit_gate(gates.CCX, [control1, control2, target])

    toffoli = ccx

    # --- Execution -----------------------------------------------------------

    def run(self, initial_state=None, params=None):
        """Apply every gate and return the final state vector."""
        params = [] if params is None else list(params)
        if len(params) != self.num_params:
            raise ValueError(
                f"Circuit has {self.num_params} parameterized gate(s) "
                f"but {len(params)} parameter(s) were given"
            )
        state = sim.zero_state(self.n) if initial_state is None else initial_state
        param_iter = iter(params)
        for gate, qubits, is_param in self.ops:
            matrix = gate(next(param_iter)) if is_param else gate
            state = sim.apply_multi_qubit_gate(state, matrix, qubits, self.n)
        return state

    def measure(self, shots=1000, initial_state=None, params=None, rng=None):
        """Run the circuit and sample every qubit ``shots`` times."""
        return sim.measure_all(self.run(initial_state, params), shots, rng=rng)

