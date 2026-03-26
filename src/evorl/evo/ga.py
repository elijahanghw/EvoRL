import jax
import jax.numpy as jnp
import time


def _mutate_float(randkey, val, init_mean, init_std,
                  mutate_power, mutate_rate, replace_rate):
    """
    Identical to tensorneat's mutate_float (common/tools.py).

    Uniformly draws r ~ U[0,1]:
      r < mutate_rate                      → perturb:  val + N(0, mutate_power)
      mutate_rate ≤ r < mutate_rate+replace_rate → replace: N(init_mean, init_std)
      otherwise                            → keep val unchanged
    """
    k1, k2, k3 = jax.random.split(randkey, 3)
    noise   = jax.random.normal(k1, ()) * mutate_power
    replace = jax.random.normal(k2, ()) * init_std + init_mean
    r       = jax.random.uniform(k3, ())
    return jnp.where(
        r < mutate_rate,
        val + noise,
        jnp.where((mutate_rate < r) & (r < mutate_rate + replace_rate), replace, val)
    )


class GA:
    """
    Genetic Algorithm operating on flat genome vectors (fixed topology).

    Mutation
    --------
    Mirrors tensorneat's DefaultMutation.mutate_values with
    conn_add = conn_delete = node_add = node_delete = 0:

      • Each weight is perturbed by N(0, weight_mutate_power) with probability
        weight_mutate_rate, or fully replaced by N(mean, std) with probability
        weight_replace_rate.
      • Each bias is treated identically with its own hyperparameters.

    Crossover
    ---------
    Mirrors tensorneat's BaseGene.crossover:
      Each gene value is drawn uniformly from either parent
      (50 / 50 element-wise coin flip).

    Selection
    ---------
    Tournament selection (size-2 by default) to choose parents.
    The fitter parent is always "parent1" in crossover (winner semantics).

    Typical usage
    -------------
        ga    = GA(population)
        state = ga.init(randkey)

        for gen in range(num_generations):
            randkey, subkey = jax.random.split(randkey)
            state, fitnesses = ga.step(state, subkey)
            print(gen, fitnesses.max())
    """

    def __init__(
        self,
        population,
        weight_mutate_power:  float = 0.5,
        weight_mutate_rate:   float = 0.2,
        weight_replace_rate:  float = 0.02,
        bias_mutate_power:    float = 0.5,
        bias_mutate_rate:     float = 0.2,
        bias_replace_rate:    float = 0.02,
        tournament_size:      int   = 2,
        elitism:              int   = 1,
    ):
        self.population        = population
        self.weight_mutate_power  = weight_mutate_power
        self.weight_mutate_rate   = weight_mutate_rate
        self.weight_replace_rate  = weight_replace_rate
        self.bias_mutate_power    = bias_mutate_power
        self.bias_mutate_rate     = bias_mutate_rate
        self.bias_replace_rate    = bias_replace_rate
        self.tournament_size   = tournament_size
        self.elitism           = elitism

        # JIT-compile the pure-JAX breeding pipeline once at construction.
        # _breed receives only arrays so JAX can fully compile it.
        self._jit_breed     = jax.jit(self._breed)
        self._jit_crossover = jax.jit(self._crossover)
        self._jit_mutate    = jax.jit(self._mutate)

    # ---------------------------------------------------------------------- #
    # High-level interface                                                     #
    # ---------------------------------------------------------------------- #

    def init(self, randkey) -> dict:
        """
        Initialise the population and return the initial GA state.

        Returns:
            state dict with key 'generation'
        """
        self.population.create_population(randkey)
        return {"generation": jnp.int32(0)}

    def step(self, state: dict, randkey) -> tuple[dict, jnp.ndarray]:
        k_eval, k_sel, k_cross, k_mut = jax.random.split(randkey, 4)

        # 1. Evaluate
        fitnesses = self.population.evaluate_population(k_eval)

        # 2–4. Breed next generation
        next_pop = self._jit_breed(self.population.pop, fitnesses, k_sel, k_cross, k_mut)

        # 5. Update population
        self.population.pop = next_pop

        new_state = {"generation": state["generation"] + 1}
        return new_state, fitnesses

    def train(self, randkey, num_generations: int, log_interval: int = 1):
        """
        Convenience training loop for the Genetic Algorithm.

        Args:
            randkey:         JAX PRNGKey
            num_generations: total number of generations to run
            log_interval:    print stats every N generations

        Returns:
            (final_state, last_fitnesses)
        """
        randkey, init_key = jax.random.split(randkey)
        state = self.init(init_key)

        pop_size    = self.population.pop_size
        repeat_times = self.population.repeat_times
        max_steps   = self.population.environment.max_steps
        steps_per_gen = pop_size * repeat_times * max_steps

        fitnesses = None
        for gen in range(num_generations):
            randkey, step_key = jax.random.split(randkey)
            t0 = time.perf_counter()
            state, fitnesses = self.step(state, step_key)
            elapsed = time.perf_counter() - t0
            fps = steps_per_gen / elapsed if elapsed > 0 else float("nan")

            if gen % log_interval == 0 or gen == num_generations - 1:
                print(
                    f"Gen {gen+1:4d}/{num_generations} | "
                    f"Fit max: {float(fitnesses.max()):8.3f}  "
                    f"mean: {float(fitnesses.mean()):8.3f} | "
                    f"FPS: {fps:8.0f}"
                )

        return state, fitnesses

    def _breed(self, pop, fitnesses, k_sel, k_cross, k_mut):
        # pop       = self.population.pop
        # pop_size  = self.population.pop_size
        pop_size = pop.shape[0]
        n_weights = self.population.genome_class.num_weights

        # --- elitism: keep top-k unchanged ---
        elite_idx = jnp.argsort(-fitnesses)[:self.elitism]
        elites    = pop[elite_idx]                          # (elitism, genome_len)

        # --- breed the rest ---
        n_offspring = pop_size - self.elitism
        k_sel1, k_sel2 = jax.random.split(k_sel)
        # parent1_idx = self._tournament_select(fitnesses, k_sel1, n_offspring)
        # parent2_idx = self._tournament_select(fitnesses, k_sel2, n_offspring)
        parent1_idx = self._roulette_select(fitnesses, k_sel1, n_offspring)
        parent2_idx = self._roulette_select(fitnesses, k_sel2, n_offspring)


        # Ensure parent1 is always the fitter one
        p1_fit = fitnesses[parent1_idx]
        p2_fit = fitnesses[parent2_idx]
        swap   = p2_fit > p1_fit
        final_p1 = jnp.where(swap, parent2_idx, parent1_idx)
        final_p2 = jnp.where(swap, parent1_idx, parent2_idx)

        parents1 = pop[final_p1]   # (n_offspring, genome_len)
        parents2 = pop[final_p2]   # (n_offspring, genome_len)

        # Crossover then mutate each offspring pair
        cross_keys = jax.random.split(k_cross, n_offspring)
        mut_keys   = jax.random.split(k_mut,   n_offspring)

        offspring = jax.vmap(self._jit_crossover)(parents1, parents2, cross_keys)
        offspring = jax.vmap(self._jit_mutate)(offspring, mut_keys)

        return jnp.concatenate([elites, offspring], axis=0)

    def _tournament_select(self, fitnesses, randkey, n):
        """
        Run `n` independent size-k tournaments and return winner indices.
        All operations are pure JAX so it can be vmapped / JIT-ted.
        """
        pop_size = self.population.pop_size
        # Draw (n, tournament_size) candidate indices
        candidates = jax.random.randint(
            randkey, shape=(n, self.tournament_size), minval=0, maxval=pop_size
        )
        # Best in each row
        winner_pos = jnp.argmax(fitnesses[candidates], axis=1)   # (n,)
        return candidates[jnp.arange(n), winner_pos]
    
    def _roulette_select(self, fitnesses, randkey, n):
        """
        Fitness-proportionate (roulette wheel) selection.
        Fitnesses are shifted to be non-negative before normalising.
        """
        # Shift so minimum fitness = 0, avoiding negative probabilities
        shifted = fitnesses - fitnesses.min()
        total   = shifted.sum()
        # Fall back to uniform if all fitnesses are equal
        probs   = jnp.where(total > 0, shifted / total, jnp.ones_like(shifted) / shifted.shape[0])
        return jax.random.choice(randkey, fitnesses.shape[0], shape=(n,), p=probs, replace=True)

    # def _crossover(self, genome1, genome2, randkey):
    #     """
    #     Uniform crossover: each gene independently taken from parent1 or parent2.
    #     Mirrors tensorneat BaseGene.crossover — coin flip per element.
    #     genome1 is always the winner (higher fitness parent).
    #     """
    #     mask = jax.random.normal(randkey, genome1.shape) > 0
    #     return jnp.where(mask, genome1, genome2)
    
    def _crossover(self, genome1, genome2, randkey):
        """
        BLX-α crossover: offspring sampled uniformly from the interval
        [min - α·d, max + α·d] where d = |genome1 - genome2|.
        genome1 is the winner (higher fitness parent).
        α=0.5 is standard; lower α = less exploration beyond parents.
        """
        alpha = 0.5
        lo = jnp.minimum(genome1, genome2)
        hi = jnp.maximum(genome1, genome2)
        d  = hi - lo
        return jax.random.uniform(
            randkey,
            shape=genome1.shape,
            minval=lo - alpha * d,
            maxval=hi + alpha * d,
        )

    def _mutate(self, genome, randkey):
        """
        Mutate every weight and bias using tensorneat's mutate_float logic.
        Weights and biases use separate hyperparameters.
        """
        pop = self.population
        n_weights = pop.genome_class.num_weights   # static Python int — safe for slicing
        genome_len = genome.shape[0]

        # Split one key per gene
        gene_keys = jax.random.split(randkey, genome_len)

        def mutate_weight(val, key):
            val = _mutate_float(
                key, val,
                pop.weight_init_mean, pop.weight_init_std,
                self.weight_mutate_power,
                self.weight_mutate_rate,
                self.weight_replace_rate,
            )
            return jnp.clip(val, pop.weight_lower_bound, pop.weight_upper_bound)

        def mutate_bias(val, key):
            val = _mutate_float(
                key, val,
                pop.bias_init_mean, pop.bias_init_std,
                self.bias_mutate_power,
                self.bias_mutate_rate,
                self.bias_replace_rate,
            )
            return jnp.clip(val, pop.bias_lower_bound, pop.bias_upper_bound)

        weights_mutated = jax.vmap(mutate_weight)(genome[:n_weights],
                                                   gene_keys[:n_weights])
        biases_mutated  = jax.vmap(mutate_bias)(genome[n_weights:],
                                                 gene_keys[n_weights:])

        return jnp.concatenate([weights_mutated, biases_mutated])
