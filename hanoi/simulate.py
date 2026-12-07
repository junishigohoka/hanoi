from .hanoi import *
from .hanoi import _check_ploidy
from .fitness import *
import numpy as np
import math, os
#import jax.numpy as jnp
from scipy.spatial.distance import squareform
from scipy.stats import binom
import concurrent.futures as futures
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

def sim_generation(mut_effect, genotype, mut_rate, fit_func, mean_0, v_0, r_0=None, ploidy=2, **kwargs):
    """
    Simulates one generation.

    Parameters
    ----------
    mut_effect : MutEffect
        Mutation effect.
    genotype : np.ndarray
        2D array of shape (L, N) representing genotype.
    mut_rate : float
        Mutation rate per locus per generation.
    fit_func : str
        Name of the fitness function.
        One of "fit_neutral", "fit_gaus", "fit_multimodal", "fit_step", "fit_sigmoid".
    mean_0 : np.ndarray
        1D array of length n representing expectation of n traits for a genotype of 0000...
    v_0 : np.ndarray
        1D array of length n representing baseline phenotypic variance (noise) of n traits
        for a genotype of 0000...
    r_0 : np.ndarray, optional
        1D array of length choose(n, 2) representing baseline correlation of noise between
        trait pairs for a genotype of 0000... Not needed if n = 1.
    ploidy : int, default 2
        Ploidy, 1 (haploid) or 2 (diploid). Genotype takes values 0, ..., ploidy.
    **kwargs
        Extra arguments passed to the fitness function.
        For more details, see `fit_neutral`, `fit_gaus`, `fit_multimodal`, `fit_step` and `fit_sigmoid`.

    Returns
    -------
    Generation
        The simulated generation.
    """
    _check_ploidy(ploidy)
    popsize = genotype.shape[1]
    
    # Breeding value
    A = comp_breed_val(mut_effect=mut_effect, genotype=genotype, ploidy=ploidy)
    
    # Phenotype
    z = sim_pheno(breed_val=A, mean_0=mean_0, v_0 = v_0, r_0 = r_0)
    
    # Phenotype to fitness
    if fit_func == "fit_gaus":
        w = fit_gaus(z=z, **kwargs)
    if fit_func == "fit_multimodal":
        w = fit_multimodal(z=z, **kwargs)
    if fit_func == "fit_neutral":
        w = fit_neutral(z=z)
    if fit_func == "fit_step":
        boxes = kwargs.get('boxes')
        w = fit_step(z=z, **kwargs)
    if fit_func == "fit_sigmoid":
        w = fit_sigmoid(z=z, **kwargs)
    
    # Germline mutation
    if mut_rate > 0:
        genotype_mut = sim_mutation(genotype=genotype, mut_rate=mut_rate, ploidy=ploidy) # This still returns nans if it is nans
    else:
        genotype_mut = genotype
    # Reproduction
    genotype_next, n_offspring = sim_reproduction(popsize, genotype_mut, w, ploidy=ploidy)
    #if n_offspring.sum() == 0:
    #    raise RuntimeError("No individuals survived")
    return Generation(genotype = genotype,
                      genotype_next = genotype_next,
                      breed_val = A, 
                      phenotype = z, 
                      fitness = w,
                      n_offspring = n_offspring,
                      ploidy = ploidy
                     )


def _all_fixed(genotype, ploidy, loci=None):
    """
    True if the watched loci are fixed (all 0 or all `ploidy`), or if the population is extinct (all nan).
    `loci` is an array of row indices, or None for all loci.
    """
    if np.all(np.isnan(genotype)):
        return True
    g = genotype if loci is None else genotype[loci]
    return bool(np.all(np.all(g == 0, axis = 1) | np.all(g == ploidy, axis = 1)))


def sim_generations(n_gen, mut_effect, genotype, mut_rate, mean_0, v_0, fit_func, r_0 = None, seed = None, record = True, ploidy = 2, loci = None, **kwargs):
    """
    Simulates multiple generations.

    Parameters
    ----------
    n_gen : int
        Number of generations to simulate.
        n_gen = 0 runs the simulation until all loci (or only the loci given by `loci`) are fixed.
    mut_effect : MutEffect
        Mutation effect.
    genotype : np.ndarray
        2D array of shape (L, N) representing the initial genotype table.
    mut_rate : float
        Mutation rate per locus per generation.
    mean_0 : np.ndarray
        1D array of length n representing expectation of n traits for a genotype of 0000...
    v_0 : np.ndarray
        1D array of length n representing baseline phenotypic variance (noise) of n traits
        for a genotype of 0000...
    fit_func : str
        Name of the fitness function.
        One of "fit_neutral", "fit_gaus", "fit_multimodal", "fit_step", "fit_sigmoid".
    r_0 : np.ndarray, optional
        1D array of length choose(n, 2) representing baseline correlation of noise between
        trait pairs for a genotype of 0000... Not needed if n = 1.
    seed : int, optional
        Seed of the random number generator.
    record : bool, default True
        Whether the intermediate generations are recorded.
    ploidy : int, default 2
        Ploidy, 1 (haploid) or 2 (diploid). Genotype takes values 0, ..., ploidy.
    loci : array-like of int, optional
        Row indices of the loci to watch when `n_gen = 0`. The simulation stops when
        these loci are fixed (all 0 or all `ploidy`). Other loci are ignored.
        If None (default), all loci are watched. Not used when `n_gen > 0`.
    **kwargs
        Extra arguments passed to the fitness function.

    Returns
    -------
    Generations or list
        If `record` is True, a `Generations` object.
        If `record` is False, a list of 2: the first element is the number of generations
        simulated, and the second is the `Generation` object of the last generation.
    """
    _check_ploidy(ploidy)
    if loci is not None:
        loci = np.atleast_1d(np.asarray(loci))
        if loci.size == 0:
            raise ValueError("loci must not be empty")
        if loci.dtype.kind not in "iu":
            raise ValueError("loci must be integer indices")
        if np.any(loci < -genotype.shape[0]) or np.any(loci >= genotype.shape[0]):
            raise ValueError("loci has an index outside the genotype table")
    if seed is not None:
        np.random.seed(seed)
    if record:
        generations_list = []
        genotype_cur = genotype
        if n_gen == 0:
            i = 0
            while not _all_fixed(genotype_cur, ploidy, loci):
                generations_list.append(
                    sim_generation(mut_effect = mut_effect, 
                                   genotype = genotype_cur, 
                                   mut_rate = mut_rate, 
                                   fit_func = fit_func, 
                                   mean_0 = mean_0,
                                   v_0 = v_0,
                                   r_0 = r_0,
                                   ploidy = ploidy,
                                   **kwargs))
                genotype_cur = generations_list[-1].genotype_next
                i+=1
        else:
            for i in range(n_gen):
                if np.all(np.isnan(genotype_cur)):
                    break
                generations_list.append(
                    sim_generation(mut_effect = mut_effect, 
                                   genotype = genotype_cur, 
                                   mut_rate = mut_rate, 
                                   fit_func = fit_func, 
                                   mean_0 = mean_0,
                                   v_0 = v_0,
                                   r_0 = r_0,
                                   ploidy = ploidy,
                                   **kwargs))
                genotype_cur = generations_list[-1].genotype_next
        generations = Generations(genotype = np.array([generation.genotype for generation in generations_list]), 
                                  genotype_next = np.array([generation.genotype_next for generation in generations_list]), 
                                  breed_val = np.array([generation.breed_val for generation in generations_list]),
                                  phenotype = np.array([generation.phenotype for generation in generations_list]),
                                  fitness = np.array([generation.fitness for generation in generations_list]),
                                  n_offspring = np.array([generation.n_offspring for generation in generations_list]),
                                  n_gen = len(generations_list),
                                  ploidy = ploidy
                                  )
        return generations
    else: # i.e. record is False
        genotype_cur = genotype
        if n_gen == 0:
            i = 0
            while not _all_fixed(genotype_cur, ploidy, loci):
                gen = sim_generation(mut_effect = mut_effect, 
                               genotype = genotype_cur, 
                               mut_rate = mut_rate, 
                               fit_func = fit_func, 
                               mean_0 = mean_0,
                               v_0 = v_0,
                               r_0 = r_0,
                               ploidy = ploidy,
                               **kwargs)
                genotype_cur = gen.genotype_next
                i+=1
        else:
            for i in range(n_gen):
                if np.all(np.isnan(genotype_cur)):
                    break
                gen = sim_generation(mut_effect = mut_effect, 
                                     genotype = genotype_cur, 
                                     mut_rate = mut_rate, 
                                     fit_func = fit_func, 
                                     mean_0 = mean_0,
                                     v_0 = v_0,
                                     r_0 = r_0,
                                     ploidy = ploidy,
                                     **kwargs)
                genotype_cur = gen.genotype_next
            i+=1 # I know this is ugly...
        return [i, gen]



def sim_mutation(genotype, mut_rate, ploidy=2):
    """
    Simulates mutation.

    Each gene copy mutates independently with probability `mut_rate`
    (0 to 1 and 1 to 0 at the same rate).

    Parameters
    ----------
    genotype : np.ndarray
        2D array representing the genotype table before mutation.
    mut_rate : float
        Mutation rate per locus per generation.
    ploidy : int, default 2
        Ploidy, 1 (haploid) or 2 (diploid).

    Returns
    -------
    np.ndarray
        2D array representing the genotype table after mutation.
    """
    _check_ploidy(ploidy)
    # Compute transition matrix. Row g: a genotype with g copies of allele 1 ends up with
    # (g copies that stay 1) + (ploidy - g copies that become 1) copies of allele 1.
    transition_matrix = np.zeros((ploidy + 1, ploidy + 1))
    for g in range(ploidy + 1):
        stay = binom.pmf(np.arange(g + 1), g, 1 - mut_rate)
        gain = binom.pmf(np.arange(ploidy - g + 1), ploidy - g, mut_rate)
        transition_matrix[g] = np.convolve(stay, gain)
    states = range(ploidy + 1)

    # Count the number of entries in the genotype matrix for each genotype
    n_sites_genotype = np.array([(genotype == i).sum() for i in states])
    # Make mapping of genotype to a set of index of the genotype matrix
    idx_sites_genotype = {i : np.where(genotype == i) for i in states}
    # Make realised transition count matrix, where (i, j) has number of sites with genotype i which mutate into j
    n_sites_muts = np.array([np.random.multinomial(n_sites_genotype[i], transition_matrix[i]) for i in states])
    # Introduce mutations
    genotype_mut = genotype.copy()
    for i in states:
        geno_muts = np.repeat(list(states), n_sites_muts[i])
        np.random.shuffle(geno_muts)
        genotype_mut[idx_sites_genotype[i]] = geno_muts
    # Return mutated genotype matrix
    return genotype_mut



def sim_pheno(breed_val: BreedVal, mean_0, v_0, r_0=None):
    """
    Simulates phenotype.

    Phenotypic noise follows a log-additive model:
    the variance of trait i of an individual is v_0[i] * exp(breed_val.ln_var[i]), and
    the correlation of noise of trait pair k is tanh(artanh(r_0[k]) + breed_val.artanh_cor[k]).

    Parameters
    ----------
    breed_val : BreedVal
        Breeding value.
    mean_0 : np.ndarray
        1D array of length n representing expectation of n traits for a genotype of 0000...
    v_0 : np.ndarray
        1D array of length n representing baseline variance (noise) of n traits
        for a genotype of 0000...
    r_0 : np.ndarray, optional
        1D array of length choose(n, 2) representing baseline correlation of noise between
        trait pairs for a genotype of 0000... Not needed if n = 1.

    Returns
    -------
    np.ndarray
        2D array of shape (N, n) representing phenotype.
        [i, j] holds the phenotype of individual i for trait j.
    """
    varcov = comp_varcov(breed_val=breed_val, v_0=v_0, r_0=r_0) # (N, n, n)
    if breed_val.n == 1:
        loc = mean_0 + breed_val.mean               # (1, N)
        sd = np.sqrt(varcov[:, 0, 0])               # (N,)
        z = np.random.normal(loc[0], sd)[:, None]   # (N, 1)
        return z
    z = np.array([np.random.multivariate_normal(mean_0 + breed_val.mean[:,i], varcov[i]) for i in range(breed_val.N)])
    return z




def sim_reproduction(popsize, genotype, fitness, ploidy=2):
    """
    Simulates reproduction.

    Parameters
    ----------
    popsize : int
        Population size N.
    genotype : np.ndarray
        2D array of shape (L, N) representing genotype of parents.
    fitness : np.ndarray
        1D array of length N representing fitness of parents.
    ploidy : int, default 2
        Ploidy, 1 (haploid) or 2 (diploid).
        Every offspring has two parents, for both ploidies, and all loci are unlinked.
        A diploid offspring gets one gamete from each parent.
        A haploid offspring copies each locus from one of its two parents, chosen at random.

    Returns
    -------
    genotype_next : np.ndarray
        2D array of shape (L, N) representing genotype of the offspring.
    n_offspring : np.ndarray
        1D array of length N whose sum is 2 * N (each offspring has two parents).
        n_offspring[i] holds the number of offspring of parent individual i.
    """
    _check_ploidy(ploidy)
    # number of offspring per genotype of each genotype
    n_loci = genotype.shape[0]
    if fitness.sum() == 0:
        genotype_next = np.full((n_loci, popsize), np.nan)
        n_offspring = np.zeros(popsize, dtype = int)
        #raise RuntimeError("Fitness of all individuals is 0")
        return genotype_next, n_offspring
    n_offspring = np.random.multinomial(n = 2 * popsize, pvals = fitness/fitness.sum())

    # index of 2N parents
    sam = np.repeat(range(popsize), n_offspring)
    # Shuffle the parents
    np.random.shuffle(sam)
    # Reshape parents so that they are in pairs
    sam = sam.reshape(popsize, 2)
    # Mating
    if ploidy == 2:
        # each parent passes one gamete, drawn independently at each locus
        genotype_next = np.random.binomial(1, genotype[:,sam]/2).sum(axis = 2)
    else:
        # each locus is copied from one of the two parents, chosen independently
        pick = np.random.binomial(1, 0.5, size = (n_loci, popsize)).astype(bool)
        genotype_next = np.where(pick, genotype[:, sam[:, 0]], genotype[:, sam[:, 1]])
    return genotype_next, n_offspring


def run_replicates(n_reps, max_workers = os.cpu_count(), seeds = None, **kwargs):
    """
    Runs `hanoi.sim_generations` many times in parallel processes.

    Parameters
    ----------
    n_reps : int
        Number of times to run `hanoi.sim_generations`.
    max_workers : int, default os.cpu_count()
        Number of CPUs to use for parallelisation.
    seeds : list of int, optional
        Seeds of the replicates. Its length must equal `n_reps`.
        If omitted, random seeds are generated.
    **kwargs
        Extra arguments passed to `hanoi.sim_generations`.
        `genotype` can be one 2D table (shared by all replicates), or a list of `n_reps`
        2D tables (or a 3D array of shape (n_reps, L, N)). In the latter case,
        replicate i starts from the i-th table.

    Returns
    -------
    list
        A list of `n_reps` results of `hanoi.sim_generations`.
        With `record=True` (default), each is a `Generations` object.
        With `record=False`, each is a list of 2: the number of generations
        and the `Generation` object of the final generation.
    """
    results = [None] * n_reps

    # generate seeds if not provided
    if seeds is None:
        ss = np.random.SeedSequence()
        seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_reps)]
    elif len(seeds) != n_reps:
        raise ValueError("Length of seeds must equal n_reps")

    # one genotype table per replicate? (list of 2D tables or 3D array)
    genotypes = None
    g = kwargs.get("genotype")
    if isinstance(g, (list, tuple)) or (isinstance(g, np.ndarray) and g.ndim == 3):
        if len(g) != n_reps:
            raise ValueError("Number of genotype tables must equal n_reps")
        genotypes = list(g)
        kwargs = {k: v for k, v in kwargs.items() if k != "genotype"}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Schedule all tasks
        futures = {
            executor.submit(sim_generations, seed=seed,
                            **(kwargs if genotypes is None else {**kwargs, "genotype": genotypes[i]})): i
            for i, seed in enumerate(seeds)
        }
        
        # Collect results as they finish
        for fut in as_completed(futures):
            idx = futures[fut]          # get the original index of this future
            results[idx] = fut.result() # store in the correct slot
    return results




def sim_genotype_coalescent(L, N, mu, seed=None, ploidy=2):
    """
    Generates a genotype table based on coalescent.

    Parameters
    ----------
    L : int
        Number of loci.
    N : int
        Population size (number of individuals).
    mu : float
        Mutation rate.
    seed : int or None, optional
        Random seed. If None (default), the result is not repeatable.
    ploidy : int, default 2
        Ploidy, 1 (haploid) or 2 (diploid). There are `ploidy * N` gene copies.
        Theta is 2 * ploidy * N * mu (4 N mu for diploids, 2 N mu for haploids).

    Returns
    -------
    np.ndarray
        Array of shape (L, N) with the genotype of N individuals at L loci.

    """
    _check_ploidy(ploidy)
    # random number generator; `rng` can be a seed (for repeatable results) or None
    rng = np.random.default_rng(seed)

    # theta = 2 * (number of gene copies) * mu = 2 * ploidy * N * mu, as in coalescent theory
    # (4 N mu for diploids, 2 N mu for haploids)
    theta = 2 * ploidy * N * mu

    # prob[i] = probability that a locus has i copies of allele 1, for i = 0, 1, ..., ploidy*N - 1
    #prob = np.empty(2 * N)

    # for i = 0, 1, ..., ploidy*N - 1 the expected fraction of loci is theta / i
    prob = np.zeros(ploidy*N)
    prob[1:] = theta / np.arange(1, ploidy * N)
    # the sum of theta / i was too big, so the probability of class 0 became negative
    if prob.sum() > 1:
        raise ValueError("theta * sum(1/i) > 1: mu is too large")
    # fill monomorphic
    prob[0] = 1 - prob.sum()


    # distribute L loci over the classes; counts[i] = number of loci with i copies
    counts = rng.multinomial(L, prob)

    # one number per locus: how many copies of allele 1 it has
    # e.g. counts = [3, 2, 1] gives copies = [0, 0, 0, 1, 1, 2]
    copies = np.repeat(np.arange(ploidy * N), counts)
    copies = rng.permutation(copies)

    # empty genotype table: L rows (loci), N columns (individuals)
    genotype = np.zeros((L, N), dtype=int)

    for locus in range(L):
        i = copies[locus]                                    # copies of allele 1 at this locus
        chosen = rng.choice(ploidy * N, size=i, replace=False)    # which gene copies carry allele 1
        for c in chosen:
            genotype[locus, c // ploidy] += 1                            # add 1 to the individual who owns gene copy c
    return genotype
