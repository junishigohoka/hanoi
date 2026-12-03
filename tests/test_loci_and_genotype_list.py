"""
Tests for the `loci` argument of sim_generations and per-replicate genotype tables in run_replicates.
"""
import numpy as np
import pytest

import hanoi

N = 20


def make_mut_effect(L):
    return hanoi.MutEffect(mean=np.zeros((1, L)), ln_var=np.zeros((1, L)),
                           artanh_cor=np.zeros((0, L)))


def run(genotype, **kw):
    return hanoi.sim_generations(0, make_mut_effect(genotype.shape[0]), genotype, 0.0,
                                 np.array([0.0]), np.array([1.0]), "fit_neutral",
                                 seed=1, ploidy=1, **kw)


def test_loci_stops_when_watched_loci_are_fixed():
    # Locus 0 is already fixed; locus 1 is polymorphic. Watching only locus 0 stops at once.
    g = np.zeros((2, N), dtype=int)
    g[1, :N // 2] = 1
    res = run(g, loci=[0])
    assert res.n_gen == 0


def test_loci_runs_until_watched_locus_is_fixed():
    g = np.zeros((2, N), dtype=int)
    g[1, :N // 2] = 1
    res = run(g, loci=[1])
    assert res.n_gen > 0
    assert res.allele_freq_last()[1] in (0.0, 1.0)


def test_loci_none_watches_all_loci():
    g = np.zeros((2, N), dtype=int)
    g[1, :N // 2] = 1
    assert run(g).n_gen == run(g, loci=[0, 1]).n_gen


def test_loci_bad_index_raises():
    g = np.zeros((2, N), dtype=int)
    with pytest.raises(ValueError):
        run(g, loci=[5])
    with pytest.raises(ValueError):
        run(g, loci=[])


def test_run_replicates_uses_one_table_per_replicate():
    L = 2
    tables = []
    for i in range(3):
        g = np.zeros((L, N), dtype=int)
        g[0, :i + 1] = 1  # table i has i + 1 copies at locus 0
        tables.append(g)
    sims = hanoi.run_replicates(
        n_reps=3, max_workers=1, n_gen=1, mut_effect=make_mut_effect(L),
        genotype=tables, mut_rate=0.0, mean_0=np.array([0.0]), v_0=np.array([1.0]),
        fit_func="fit_neutral", ploidy=1, record=True)
    for i, s in enumerate(sims):
        assert np.array_equal(s.genotype[0], tables[i])


def test_run_replicates_accepts_3d_array_and_checks_length():
    L = 2
    arr = np.zeros((3, L, N), dtype=int)
    kw = dict(n_gen=1, mut_effect=make_mut_effect(L), mut_rate=0.0, mean_0=np.array([0.0]),
              v_0=np.array([1.0]), fit_func="fit_neutral", ploidy=1, max_workers=1)
    assert len(hanoi.run_replicates(n_reps=3, genotype=arr, **kw)) == 3
    with pytest.raises(ValueError):
        hanoi.run_replicates(n_reps=2, genotype=arr, **kw)
