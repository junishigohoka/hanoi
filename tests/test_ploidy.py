"""Tests for the `ploidy` argument (1 = haploid, 2 = diploid)."""
import numpy as np
import pytest
import hanoi


def make_mut_effect(L):
    # One trait, so artanh_cor has zero rows.
    return hanoi.MutEffect(mean=np.full((1, L), 0.5),
                           ln_var=np.zeros((1, L)),
                           artanh_cor=np.zeros((0, L)))


def test_invalid_ploidy_raises():
    # Only 1 and 2 are allowed.
    genotype = np.zeros((3, 10), dtype=int)
    with pytest.raises(ValueError):
        hanoi.sim_mutation(genotype, 0.1, ploidy=3)


def test_breed_val_scales_with_ploidy():
    # Breeding value is the average effect over gene copies, so an individual
    # carrying allele 1 on all its copies has the same value in both ploidies.
    M = make_mut_effect(2)
    haploid = hanoi.comp_breed_val(M, np.array([[1], [0]]), ploidy=1)
    diploid = hanoi.comp_breed_val(M, np.array([[2], [0]]), ploidy=2)
    assert haploid.mean[0, 0] == pytest.approx(0.5)
    assert diploid.mean[0, 0] == pytest.approx(0.5)


def test_haploid_reproduction_has_2N_slots_and_stays_binary():
    np.random.seed(1)
    genotype = np.array([[0, 1, 0, 1, 1]])
    child, n_off = hanoi.sim_reproduction(5, genotype, np.ones(5), ploidy=1)
    assert n_off.sum() == 10
    assert child.shape == (1, 5)
    assert set(np.unique(child)) <= {0, 1}


def test_haploid_loci_are_unlinked():
    # Parents carry either 00 or 11. With linked loci, children would only be 00 or 11.
    # With unlinked loci, a child is mixed (01 or 10) with probability 1/2 * 1/2 = 1/4:
    # the two loci pick different parents (1/2) and the two parents differ (1/2).
    np.random.seed(2)
    N = 4000
    genotype = np.zeros((2, N), dtype=int)
    genotype[:, N // 2:] = 1
    child, _ = hanoi.sim_reproduction(N, genotype, np.ones(N), ploidy=1)
    mixed = (child[0] != child[1]).mean()
    assert 0.22 < mixed < 0.28    # expected 0.25


def test_diploid_reproduction_has_2N_slots():
    np.random.seed(1)
    genotype = np.array([[0, 1, 2, 1, 2]])
    _, n_off = hanoi.sim_reproduction(5, genotype, np.ones(5), ploidy=2)
    assert n_off.sum() == 10


@pytest.mark.parametrize("ploidy", [1, 2])
def test_mutation_stays_in_range_and_rate(ploidy):
    # With mutation rate 0 nothing changes; with rate 1 every copy flips.
    np.random.seed(2)
    genotype = np.random.randint(0, ploidy + 1, size=(20, 30))
    assert np.array_equal(hanoi.sim_mutation(genotype, 0.0, ploidy=ploidy), genotype)
    flipped = hanoi.sim_mutation(genotype, 1.0, ploidy=ploidy)
    assert np.array_equal(flipped, ploidy - genotype)


def test_haploid_runs_to_fixation_with_allele_freq():
    # Run until all loci are fixed; allele frequencies must then be 0 or 1.
    g = hanoi.sim_genotype_coalescent(4, 50, 0.0005, seed=1, ploidy=1)
    res = hanoi.sim_generations(0, make_mut_effect(4), g, 0.0, np.array([0.0]),
                                np.array([1.0]), "fit_neutral", seed=2, ploidy=1)
    assert set(np.unique(res.allele_freq_last())) <= {0.0, 1.0}


def test_coalescent_genotype_range():
    g1 = hanoi.sim_genotype_coalescent(50, 20, 0.001, seed=3, ploidy=1)
    g2 = hanoi.sim_genotype_coalescent(50, 20, 0.001, seed=3, ploidy=2)
    assert g1.max() <= 1
    assert g2.max() <= 2
