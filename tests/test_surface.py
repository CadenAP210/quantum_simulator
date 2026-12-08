import numpy as np
import pytest

from quantum_simulator import surface as sf


@pytest.mark.parametrize("d", [3, 5, 7])
def test_layout(d):
    c = sf.RotatedSurfaceCode(d)
    m = (d * d - 1) // 2
    assert len(c.x_checks) == len(c.z_checks) == m
    # every data qubit is in one or two checks of each type
    assert set(c.hx.sum(0)) <= {1, 2} and set(c.hz.sum(0)) <= {1, 2}
    # one logical qubit: n - rank(Hx) - rank(Hz) = 1 over GF(2)
    assert c.n - _rank2(c.hx) - _rank2(c.hz) == 1


def _rank2(h):
    h = h.copy() % 2
    r = 0
    for col in range(h.shape[1]):
        piv = [i for i in range(r, h.shape[0]) if h[i, col]]
        if not piv:
            continue
        h[[r, piv[0]]] = h[[piv[0], r]]
        for i in range(h.shape[0]):
            if i != r and h[i, col]:
                h[i] ^= h[r]
        r += 1
    return r


def test_rejects_even_distance():
    with pytest.raises(ValueError):
        sf.RotatedSurfaceCode(4)


@pytest.mark.parametrize("d", [3, 5, 7])
def test_union_find_corrects_every_error_up_to_half_the_distance(d):
    assert sf.corrects_all_up_to(d, (d - 1) // 2) == 0


def test_some_errors_just_above_half_the_distance_fail():
    assert sf.corrects_all_up_to(3, 2) > 0


def test_lookup_decoder_is_optimal_at_d3():
    assert sf.corrects_all_up_to(3, 1, "lookup") == 0
    assert sf.corrects_all_up_to(3, 2, "lookup") <= sf.corrects_all_up_to(3, 2)


def test_decoder_always_clears_the_syndrome():
    rng = np.random.default_rng(0)
    c = sf.RotatedSurfaceCode(7)
    g = c.graph("X")
    for _ in range(300):
        e = (rng.random(c.n) < 0.15).astype(np.uint8)
        r = e ^ g.decode(g.syndrome(e))
        assert not ((c.hz.astype(int) @ r) % 2).any()


def test_bigger_codes_help_below_threshold_and_hurt_above():
    rng = np.random.default_rng(1)
    low = [sf.code_capacity(d, 0.03, 4000, rng) for d in (3, 7)]
    high = [sf.code_capacity(d, 0.16, 2000, rng) for d in (3, 7)]
    assert low[1] < low[0] / 3
    assert high[1] > high[0]


def test_phenomenological_decoding_handles_measurement_errors():
    rng = np.random.default_rng(2)
    ph = sf.Phenomenological(5)
    # a lone measurement error makes two detection events stacked in time; the decoder must not touch the data
    events = np.zeros(ph.graph.nv, dtype=np.uint8)
    m = ph.m
    events[3] = events[3 + m] = 1
    c = ph.graph.decode(events)
    assert not c[: ph.n_space].any() and c[ph.n_space:].sum() == 1
    assert ph.logical_error_rate(0.01, 500, rng) < 0.02


@pytest.mark.parametrize("q", range(9))
def test_tableau_syndrome_circuit_finds_and_fixes_single_errors(q):
    code = sf.RotatedSurfaceCode(3)
    rng = np.random.default_rng(q)
    for P in "XYZ":
        zl, dx, dz = sf.tableau_memory(3, [(q, P)], rng)
        e = np.zeros(9, dtype=np.uint8)
        e[q] = 1
        assert zl == 1
        assert np.array_equal(dz, (code.hz.astype(int) @ e) % 2 if P in "XY" else np.zeros(4))
        assert np.array_equal(dx, (code.hx.astype(int) @ e) % 2 if P in "ZY" else np.zeros(4))


def test_tableau_logical_error_from_a_full_column():
    """X on a whole column is the logical X: no syndrome, and |0_L> becomes |1_L>."""
    d = 3
    zl, dx, dz = sf.tableau_memory(d, [(r * d, "X") for r in range(d)], np.random.default_rng(5))
    assert zl == -1 and not dx.any() and not dz.any()
