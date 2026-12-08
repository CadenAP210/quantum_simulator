"""Every error-correction number in the README. Writes results/qec.json, and results/thresholds.png if matplotlib
is installed. Takes about three minutes.

    python examples/qec_experiments.py
"""

import itertools
import json
from math import comb
import time
from pathlib import Path

import numpy as np

from quantum_simulator import codes, gates
from quantum_simulator import surface as sf
from quantum_simulator.stabilizer import Tableau, pauli_matrix_string
from quantum_simulator import simulator as sim

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def log(*a):
    print(*a, flush=True)


def small_codes(rng):
    out = {}
    for name, make in codes.ALL.items():
        c = make()
        kind = {"bit_flip": "bit_flip", "phase_flip": "phase_flip"}.get(name, "depolarizing")
        A = c.failure_counts(kind)
        # every single-qubit error the code is meant to handle, as a Pauli and as a random rotation
        letters = c.alphabet
        worst_pauli = min(c.run(0.6, 0.8j, error="".join(l if i == q else "I" for i in range(c.n)), rng=rng)
                          for q in range(c.n) for l in letters)
        worst_unitary = None
        if letters == "XYZ":
            worst_unitary = min(c.run(rng.normal() + 1j * rng.normal(), rng.normal(),
                                      unitary=(q, gates.U(*rng.uniform(0, 2 * np.pi, 3))), rng=rng)
                                for q in range(c.n) for _ in range(5))
        # the quantum circuit fails on exactly the errors the classical bookkeeping says it should
        disagree = checked = 0
        for w in (1, 2):
            for qs in itertools.combinations(range(c.n), w):
                for ls in itertools.product(letters, repeat=w):
                    e = ["I"] * c.n
                    for q, l in zip(qs, ls):
                        e[q] = l
                    e = "".join(e)
                    quantum = c.run(0.3 + 0.4j, 0.86, error=e, rng=rng) < 1 - 1e-9
                    disagree += quantum != c.fails(e)
                    checked += 1
        mc = []
        for p in (0.02, 0.05, 0.1):
            shots = 4000
            est = c.monte_carlo(p, shots, kind, rng)
            exact = c.exact_logical_error_rate(p, kind, A)
            mc.append({"p": p, "exact": exact, "monte_carlo": est, "shots": shots,
                       "z": (est - exact) / np.sqrt(exact * (1 - exact) / shots)})
        out[name] = {"name": c.name, "n": c.n, "noise": kind, "failures_by_weight": A.tolist(),
                     "worst_pauli_fidelity": worst_pauli, "worst_unitary_fidelity": worst_unitary,
                     "checked_errors": checked, "disagreements": disagree, "monte_carlo": mc}
        log(f"{c.name:20s} A_w {A.tolist()}  worst fidelity: Pauli {worst_pauli:.15f}"
            + (f", rotation {worst_unitary:.15f}" if worst_unitary is not None else "")
            + f"  circuit vs bookkeeping: {disagree} disagreements in {checked}")
        for r in mc:
            log(f"    p = {r['p']:<5} exact {r['exact']:.5f}  circuit Monte Carlo {r['monte_carlo']:.5f}  (z = {r['z']:+.2f})")
    return out


def tableau_check(rng, trials=300):
    """Random Clifford circuits with measurements on both simulators."""
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(1, 7))
        t = Tableau(n, rng=rng)
        psi = sim.zero_state(n)
        for _ in range(40):
            k = rng.integers(5)
            a = int(rng.integers(n))
            if k == 0:
                t.h(a); psi = sim.apply_gate(psi, gates.H, a)
            elif k == 1:
                t.s(a); psi = sim.apply_gate(psi, gates.S, a)
            elif k == 2:
                t.x_gate(a); psi = sim.apply_gate(psi, gates.X, a)
            elif k == 3 and n > 1:
                b = int(rng.integers(n - 1)); b += b >= a
                t.cnot(a, b); psi = sim.apply_two_qubit_gate(psi, gates.CNOT, a, b)
            elif k == 4:
                bits = (np.arange(2**n) >> (n - 1 - a)) & 1
                p1 = float(np.sum(np.abs(psi[bits == 1]) ** 2))
                m, det = t.measure(a)
                bad += (det and abs(p1 - m) > 1e-9) or (not det and abs(p1 - 0.5) > 1e-9)
                psi = np.where(bits == m, psi, 0)
                psi = psi / np.linalg.norm(psi)
        for s in t.stabilizers():
            bad += np.abs(pauli_matrix_string(sim.apply_gate, s, psi) - psi).max() > 1e-9
    log(f"tableau vs state vector: {trials} random Clifford circuits, {bad} mismatches")
    return {"trials": trials, "mismatches": int(bad)}


def surface_checks(rng):
    out = {"exhaustive": [], "tableau": {}}
    for d in (3, 5, 7):
        w = (d - 1) // 2
        t = time.time()
        f_low = sf.corrects_all_up_to(d, w)
        n = d * d
        # failures of weight exactly w + 1 (exhaustive for d <= 7)
        f_next = sf.corrects_all_up_to(d, w + 1) - f_low
        total_next = comb(n, w + 1)
        row = {"d": d, "max_weight_corrected": w, "failures_up_to_w": f_low, "weight_next": w + 1,
               "failures_next": f_next, "errors_next": total_next}
        out["exhaustive"].append(row)
        log(f"d = {d}: all X errors of weight <= {w} corrected ({f_low} failures); weight {w + 1}: "
            f"{f_next} of {total_next} fail  [{time.time() - t:.1f} s]")
    lut3 = sf.corrects_all_up_to(3, 2, "lookup") - sf.corrects_all_up_to(3, 1, "lookup")
    out["lookup_d3_weight2"] = lut3
    log(f"d = 3, weight 2: exact minimum-weight decoding fails {lut3} of 36 (union-find "
        f"{out['exhaustive'][0]['failures_next']})")

    # the circuit on the tableau: each single error, then random multi-qubit errors against the classical model
    code = sf.RotatedSurfaceCode(3)
    ok = 0
    for q in range(9):
        for P in "XYZ":
            zl, dx, dz = sf.tableau_memory(3, [(q, P)], rng)
            e = np.zeros(9, dtype=np.uint8)
            e[q] = 1
            want_z = (code.hz.astype(int) @ e) % 2 if P in "XY" else 0 * code.hz[:, 0]
            want_x = (code.hx.astype(int) @ e) % 2 if P in "ZY" else 0 * code.hx[:, 0]
            ok += zl == 1 and np.array_equal(dz, want_z) and np.array_equal(dx, want_x)
    agree = trials = 0
    for d in (3, 5):
        c = sf.RotatedSurfaceCode(d)
        gx = c.graph("X")
        for _ in range(150):
            ex = (rng.random(c.n) < 0.08).astype(np.uint8)
            errs = [(int(q), "X") for q in np.flatnonzero(ex)]
            zl, _, _ = sf.tableau_memory(d, errs, rng)
            r = ex ^ gx.decode(gx.syndrome(ex))
            predicted = 1 - 2 * (int(r.astype(int) @ c.logical_z) % 2)
            agree += zl == predicted
            trials += 1
    out["tableau"] = {"single_ok": int(ok), "single_total": 27, "random_agree": int(agree), "random_total": trials}
    log(f"tableau syndrome circuit (17 qubits at d = 3): {ok}/27 single errors give the predicted syndrome and the "
        f"memory survives; random X errors at d = 3 and 5: {agree}/{trials} agree with the classical decoder")
    return out


def crossings(ps, rates):
    """Where consecutive distances' curves cross, by linear interpolation of log(p_L)."""
    ds = sorted(rates)
    out = []
    for a, b in zip(ds, ds[1:]):
        ra, rb = np.log(np.maximum(rates[a], 1e-9)), np.log(np.maximum(rates[b], 1e-9))
        diff = rb - ra
        idx = np.flatnonzero((diff[:-1] < 0) & (diff[1:] >= 0))
        if idx.size:
            i = idx[0]
            t = -diff[i] / (diff[i + 1] - diff[i])
            out.append({"pair": [a, b], "p": float(ps[i] + t * (ps[i + 1] - ps[i]))})
    return out


def thresholds(rng):
    res = {}
    t = time.time()
    ps = np.round(np.arange(0.06, 0.1251, 0.005), 4)
    ds = (3, 5, 7, 9, 11, 13)
    shots = 20000
    rates = {d: np.array([sf.code_capacity(d, p, shots, rng) for p in ps]) for d in ds}
    res["code_capacity"] = {"p": ps.tolist(), "shots": shots, "rates": {str(d): rates[d].tolist() for d in ds},
                            "crossings": crossings(ps, rates)}
    log(f"code capacity ({shots} shots per point, {time.time() - t:.0f} s)")
    for d in ds:
        log(f"  d = {d:2d}: " + " ".join(f"{r:.4f}" for r in rates[d]))
    log("  crossings:", [(c["pair"], round(c["p"], 4)) for c in res["code_capacity"]["crossings"]])

    t = time.time()
    low = {}
    for d in (3, 5, 7, 9):
        low[d] = sf.code_capacity(d, 0.03, 100000, rng)
    res["low_p"] = {"p": 0.03, "shots": 100000, "rates": {str(d): v for d, v in low.items()}}
    log(f"p = 0.03, 100000 shots: " + ", ".join(f"d = {d}: {v:.2e}" for d, v in low.items())
        + f"  [{time.time() - t:.0f} s]")

    t = time.time()
    ps2 = np.round(np.arange(0.015, 0.0351, 0.0025), 4)
    ds2 = (3, 5, 7, 9)
    shots2 = 6000
    rates2 = {d: np.array([sf.Phenomenological(d).logical_error_rate(p, shots2, rng) for p in ps2]) for d in ds2}
    res["phenomenological"] = {"p": ps2.tolist(), "shots": shots2, "rates": {str(d): rates2[d].tolist() for d in ds2},
                               "crossings": crossings(ps2, rates2)}
    log(f"phenomenological, d rounds ({shots2} shots per point, {time.time() - t:.0f} s)")
    for d in ds2:
        log(f"  d = {d}: " + " ".join(f"{r:.4f}" for r in rates2[d]))
    log("  crossings:", [(c["pair"], round(c["p"], 4)) for c in res["phenomenological"]["crossings"]])
    return res


def plot(res):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not installed: no plot")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in ((axes[0], "code_capacity", "Code capacity (bit flips, perfect syndromes)"),
                           (axes[1], "phenomenological", "Phenomenological (noisy syndromes, d rounds)")):
        r = res[key]
        for d, rates in r["rates"].items():
            ax.plot(r["p"], rates, "o-", ms=3, label=f"d = {d}")
        ax.set_yscale("log")
        ax.set_xlabel("physical error rate p")
        ax.set_ylabel("logical error rate")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "thresholds.png", dpi=150)
    log("wrote results/thresholds.png")


def main():
    t0 = time.time()
    rng = np.random.default_rng(2024)
    OUT.mkdir(exist_ok=True)
    res = {"small_codes": small_codes(rng), "tableau": tableau_check(rng), "surface": surface_checks(rng)}
    res.update(thresholds(rng))
    res["seconds"] = round(time.time() - t0, 1)
    (OUT / "qec.json").write_text(json.dumps(res, indent=1, default=float))
    plot(res)
    log(f"done in {res['seconds']} s")


if __name__ == "__main__":
    main()
