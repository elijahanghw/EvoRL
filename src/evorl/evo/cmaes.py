import csv
import jax
import jax.numpy as jnp
import numpy as np
import os
import time


class CMAES:
    """
    CMA-ES (Covariance Matrix Adaptation Evolution Strategy).

    Takes a Population instance and drives the full evolutionary loop.

    Typical usage
    -------------
        cmaes = CMAES(population, sigma0=0.3)
        cmaes_state = cmaes.init(randkey)

        for gen in range(num_generations):
            randkey, subkey = jax.random.split(randkey)
            cmaes_state, fitnesses = cmaes.step(cmaes_state, subkey)
            print(gen, fitnesses.max())

    State dict keys
    ---------------
    mean       : (n,)    – current distribution mean
    sigma      : scalar  – global step size
    C          : (n, n)  – covariance matrix
    p_c        : (n,)    – evolution path for C
    p_s        : (n,)    – evolution path for sigma
    B          : (n, n)  – eigenvectors of C  (C = B D² Bᵀ)
    D          : (n,)    – square-roots of eigenvalues of C
    inv_sqrt_C : (n, n)  – C^{-1/2}, used for CSA
    eigeneval  : int     – number of eigen-decompositions performed
    generation : int     – generation counter
    """

    def __init__(self, population, sigma0: float = 0.3):
        """
        Args:
            population: a Population instance (provides genome_class, pop_size,
                        evaluate_population, and the .pop attribute)
            sigma0:     initial step size
        """
        self.population = population
        self.sigma0 = sigma0
        n   = population.genome_class.genome_length
        lam = population.pop_size

        # ------------------------------------------------------------------ #
        # Selection / recombination weights  (standard CMA-ES formula)        #
        # ------------------------------------------------------------------ #
        mu = lam // 2           # number of parents selected
        raw_w = jnp.array([jnp.log(mu + 0.5) - jnp.log(i + 1.0)
                            for i in range(mu)])
        weights = raw_w / raw_w.sum()               # normalised, sum to 1
        mu_eff  = 1.0 / (weights ** 2).sum()        # effective population size

        # ------------------------------------------------------------------ #
        # Adaptation parameters                                               #
        # ------------------------------------------------------------------ #
        # Step-size control (CSA)
        c_s  = (mu_eff + 2) / (n + mu_eff + 5)
        d_s  = 1 + 2 * max(0, jnp.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_s
        chi_n = jnp.sqrt(n) * (1 - 1/(4*n) + 1/(21*n**2))  # E[||N(0,I)||]

        # Covariance matrix adaptation (CMA)
        c_c  = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        c_1  = 2 / ((n + 1.3)**2 + mu_eff)
        c_mu = min(
            1 - c_1,
            2 * (mu_eff - 2 + 1/mu_eff) / ((n + 2)**2 + mu_eff)
        )

        self.n       = n
        self.lam     = lam
        self.mu      = mu
        self.weights = weights
        self.mu_eff  = float(mu_eff)
        self.c_s     = float(c_s)
        self.d_s     = float(d_s)
        self.chi_n   = float(chi_n)
        self.c_c     = float(c_c)
        self.c_1     = float(c_1)
        self.c_mu    = float(c_mu)
        self.sigma0  = sigma0

        # JIT-compile the pure-JAX ask/tell kernels once at construction.
        # All hyperparameters are captured by closure — no retracing.
        self.ask  = jax.jit(self._ask_impl)
        self.tell = jax.jit(self._tell_impl)

    # ---------------------------------------------------------------------- #
    # Public API                                                               #
    # ---------------------------------------------------------------------- #

    def init_state(self, mean: jnp.ndarray) -> dict:
        """
        Create the initial CMA-ES state from a starting mean vector.

        Args:
            mean: flat array of length `genome_length`

        Returns:
            state dict
        """
        n = self.n
        return {
            "mean":        mean.astype(jnp.float32),
            "sigma":       jnp.float32(self.sigma0),
            "C":           jnp.eye(n, dtype=jnp.float32),
            "p_c":         jnp.zeros(n, dtype=jnp.float32),
            "p_s":         jnp.zeros(n, dtype=jnp.float32),
            "B":           jnp.eye(n, dtype=jnp.float32),
            "D":           jnp.ones(n, dtype=jnp.float32),
            "inv_sqrt_C":  jnp.eye(n, dtype=jnp.float32),
            "eigeneval":   jnp.int32(0),
            "generation":  jnp.int32(0),
        }

    def _ask_impl(self, state: dict, randkey) -> jnp.ndarray:
        """
        Sample λ offspring from the current distribution.

            x_k = mean + sigma * B @ (D * z_k),   z_k ~ N(0, I)

        Args:
            state:   current CMA-ES state dict
            randkey: JAX PRNGKey

        Returns:
            offspring: array of shape (lam, n)
        """
        mean  = state["mean"]
        sigma = state["sigma"]
        B     = state["B"]
        D     = state["D"]

        # Sample z ~ N(0, I),  shape (lam, n)
        z = jax.random.normal(randkey, (self.lam, self.n))

        # Transform:  x = mean + sigma * B @ diag(D) @ zᵀ
        # (B @ (D * z.T)).T  ==  z * D  @ B.T
        offspring = mean + sigma * (z * D) @ B.T
        return offspring

    def _tell_impl(self, state: dict, offspring: jnp.ndarray,
             fitnesses: jnp.ndarray) -> dict:
        """
        Update the CMA-ES distribution from evaluated offspring.

        Args:
            state:     current CMA-ES state dict
            offspring: array of shape (lam, n)
            fitnesses: array of shape (lam,) — higher is better

        Returns:
            new_state dict
        """
        n       = self.n
        mu      = self.mu
        weights = self.weights
        mean    = state["mean"]
        sigma   = state["sigma"]
        C       = state["C"]
        p_c     = state["p_c"]
        p_s     = state["p_s"]
        B       = state["B"]
        D       = state["D"]
        inv_sqrt_C = state["inv_sqrt_C"]

        # ---- 1. Rank and select top-µ individuals (descending fitness) ---- #
        sorted_idx = jnp.argsort(-fitnesses)          # best first
        best       = offspring[sorted_idx[:mu]]        # (mu, n)

        # ---- 2. Weighted recombination → new mean ---- #
        new_mean = (weights[:, None] * best).sum(axis=0)

        # ---- 3. Step-size control path (CSA) ---- #
        step   = (new_mean - mean) / sigma             # (n,)
        p_s_new = ((1 - self.c_s) * p_s
                   + jnp.sqrt(self.c_s * (2 - self.c_s) * self.mu_eff)
                   * inv_sqrt_C @ step)

        # ---- 4. Heaviside indicator for p_c update ---- #
        h_sig = (jnp.linalg.norm(p_s_new) /
                 jnp.sqrt(1 - (1 - self.c_s) ** (2 * (state["generation"] + 1)))
                 < (1.4 + 2 / (n + 1)) * self.chi_n).astype(jnp.float32)

        # ---- 5. Covariance path (rank-1 update path) ---- #
        p_c_new = ((1 - self.c_c) * p_c
                   + h_sig * jnp.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff)
                   * step)

        # ---- 6. Covariance matrix update ---- #
        # Rank-1
        rank1 = self.c_1 * jnp.outer(p_c_new, p_c_new)
        # Rank-µ
        y_k   = (best - mean) / sigma                  # (mu, n)
        rankmu = self.c_mu * (weights[:, None, None]
                              * y_k[:, :, None] * y_k[:, None, :]).sum(axis=0)
        # Diagonal correction for h_sig
        c_s_correction = self.c_1 * self.c_c * (2 - self.c_c)

        C_new = ((1 + c_s_correction - self.c_1 - self.c_mu) * C
                 + rank1 + rankmu)

        # ---- 7. Step-size update (CSA) ---- #
        sigma_new = sigma * jnp.exp(
            (self.c_s / self.d_s) * (jnp.linalg.norm(p_s_new) / self.chi_n - 1)
        )

        sigma_new = jnp.minimum(sigma_new, 10000.0)  # prevent explosions

        # ---- 8. Lazy eigen-decomposition ---- #
        # Recompute B, D every ~lam/(c_1+c_mu)/n steps (standard heuristic)
        update_freq = max(1, int(self.lam / (self.c_1 + self.c_mu) / n / 10))
        gen = state["generation"]

        def do_eigen(_):
            C_sym = jnp.tril(C_new) + jnp.tril(C_new, -1).T   # enforce symmetry
            eigvals, B_ = jnp.linalg.eigh(C_sym)
            eigvals     = jnp.maximum(eigvals, 1e-20)           # numerical safety
            D_          = jnp.sqrt(eigvals)
            inv_sqrt_C_ = (B_ * (1.0 / D_)[None, :]) @ B_.T
            return B_, D_, inv_sqrt_C_

        def skip_eigen(_):
            return B, D, inv_sqrt_C

        B_new, D_new, inv_sqrt_C_new = jax.lax.cond(
            gen % update_freq == 0,
            do_eigen, skip_eigen, operand=None
        )

        return {
            "mean":       new_mean,
            "sigma":      sigma_new,
            "C":          C_new,
            "p_c":        p_c_new,
            "p_s":        p_s_new,
            "B":          B_new,
            "D":          D_new,
            "inv_sqrt_C": inv_sqrt_C_new,
            "eigeneval":  state["eigeneval"] + jnp.int32(gen % update_freq == 0),
            "generation": gen + 1,
        }

    # ---------------------------------------------------------------------- #
    # High-level interface — operates directly on the Population              #
    # ---------------------------------------------------------------------- #

    def init(self, randkey) -> dict:
        """
        Initialise the CMA-ES state.

        Creates the population with `create_population`, then sets the
        distribution mean to the average of the initial population.

        Args:
            randkey: JAX PRNGKey

        Returns:
            initial CMA-ES state dict
        """
        k1, k2 = jax.random.split(randkey)
        self.population.create_population(k1)
        mean = self.population.pop.mean(axis=0)
        return self.init_state(mean)

    def step(self, state: dict, randkey) -> tuple[dict, jnp.ndarray]:
        """
        Run one full generation:
            1. ask  — sample λ offspring from the distribution
            2. load — set population.pop to the new offspring
            3. eval — evaluate all individuals via population.evaluate_population
            4. tell — update the CMA-ES distribution

        Args:
            state:   current CMA-ES state dict
            randkey: JAX PRNGKey

        Returns:
            (new_state, fitnesses)
                new_state  – updated CMA-ES state dict
                fitnesses  – array of shape (pop_size,)
        """
        k_ask, k_eval = jax.random.split(randkey)

        # 1. Generate offspring
        offspring = self.ask(state, k_ask)

        # 2. Load into population
        self.population.pop = offspring

        # 3. Evaluate
        fitnesses = self.population.evaluate_population(k_eval)

        # 4. Update distribution
        new_state = self.tell(state, offspring, fitnesses)

        return new_state, fitnesses

    def train(self, randkey, num_generations: int, log_interval: int = 1,
              save_interval: int = 0, save_dir: str = "logs/cmaes"):
        """
        Convenience training loop for CMA-ES.

        Args:
            randkey:         JAX PRNGKey
            num_generations: total number of generations to run
            log_interval:    print stats every N generations
            save_interval:   save logs + best genome every N generations
                             (0 = disabled)
            save_dir:        directory to write ``log.csv`` and
                             ``best_genome_gen{N}.npy`` into

        Returns:
            (final_state, last_fitnesses)
        """
        randkey, init_key = jax.random.split(randkey)
        state = self.init(init_key)

        pop_size    = self.population.pop_size
        repeat_times = self.population.repeat_times
        max_steps   = self.population.environment.max_steps
        steps_per_gen = pop_size * repeat_times * max_steps

        # ---- set up logging ---- #
        if save_interval > 0:
            os.makedirs(save_dir, exist_ok=True)
            log_path = os.path.join(save_dir, "log.csv")
            csv_file = open(log_path, "w", newline="")
            writer = csv.writer(csv_file)
            writer.writerow(["generation", "fit_max", "fit_mean", "sigma", "fps"])
        else:
            csv_file = None
            writer   = None

        fitnesses = None
        try:
            for gen in range(num_generations):
                randkey, step_key = jax.random.split(randkey)
                t0 = time.perf_counter()
                state, fitnesses = self.step(state, step_key)
                elapsed = time.perf_counter() - t0
                fps = steps_per_gen / elapsed if elapsed > 0 else float("nan")

                fit_max  = float(fitnesses.max())
                fit_mean = float(fitnesses.mean())
                sigma    = float(state["sigma"])

                if gen % log_interval == 0 or gen == num_generations - 1:
                    print(
                        f"Gen {gen+1:4d}/{num_generations} | "
                        f"Fit max: {fit_max:8.3f}  "
                        f"mean: {fit_mean:8.3f} | "
                        f"sigma: {sigma:.4f} | "
                        f"FPS: {fps:8.0f}"
                    )

                is_save_step = save_interval > 0 and gen % save_interval == 0
                is_last_gen  = gen == num_generations - 1

                if is_save_step or (save_interval > 0 and is_last_gen):
                    # --- append row to CSV --- #
                    writer.writerow([gen + 1, fit_max, fit_mean, sigma, f"{fps:.1f}"])
                    csv_file.flush()

                    # --- save best genome --- #
                    best_idx    = int(fitnesses.argmax())
                    best_genome = np.array(self.population.pop[best_idx])
                    label       = "final" if is_last_gen else f"gen{gen+1}"
                    genome_path = os.path.join(save_dir, f"best_genome_{label}.npy")
                    np.save(genome_path, best_genome)
        finally:
            if csv_file is not None:
                csv_file.close()

        return state, fitnesses
