import csv
import jax
import jax.numpy as jnp
import numpy as np
import os
import time


class ES:
    def __init__(self, population, sigma: float = 0.1, lr: float = 0.001):
        """
        Args:
            population: a Population instance (provides genome_class, pop_size,
                        evaluate_population, and the .pop attribute)
            sigma0:     initial step size
        """
        self.population = population
        self.sigma = sigma
        self.learning_rate = lr
        n   = population.genome_class.genome_length
        lam = population.pop_size

        self.n       = n
        self.lam     = lam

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
            "sigma":       jnp.float32(self.sigma),
            "generation":  jnp.int32(0),
        }

    def _ask_impl(self, state: dict, randkey) -> jnp.ndarray:
        mean  = state["mean"]
        sigma = state["sigma"]

        # Sample z ~ N(0, I),  shape (lam, n)
        z = jax.random.normal(randkey, (self.lam, self.n))
        offspring = mean + sigma * z
        return offspring, z

    def _tell_impl(self, state: dict, offspring: jnp.ndarray,
             fitnesses: jnp.ndarray, z:jnp.ndarray) -> dict:
        n       = self.n
        mean    = state["mean"]
        sigma   = state["sigma"]
        gen     = state["generation"]

        normalized = (fitnesses - fitnesses.mean()) / (fitnesses.std() + 1e-8)

        new_mean = mean + (self.learning_rate / (self.lam * self.sigma)) * (normalized[:, None] * z).sum(axis=0)

        return {
            "mean":       new_mean,
            "sigma":      sigma,
            "generation": gen + 1,
        }

    # ---------------------------------------------------------------------- #
    # High-level interface — operates directly on the Population              #
    # ---------------------------------------------------------------------- #

    def init(self, randkey) -> dict:
        k1, k2 = jax.random.split(randkey)
        self.population.create_population(k1)
        mean = self.population.pop.mean(axis=0)
        return self.init_state(mean)

    def step(self, state: dict, randkey) -> tuple[dict, jnp.ndarray]:
        k_ask, k_eval = jax.random.split(randkey)

        # 1. Generate offspring
        offspring, z = self.ask(state, k_ask)

        # 2. Load into population
        self.population.pop = offspring

        # 3. Evaluate
        fitnesses = self.population.evaluate_population(k_eval)

        # 4. Update distribution
        new_state = self.tell(state, offspring, fitnesses, z)

        return new_state, fitnesses

    def train(self, randkey, num_generations: int, log_interval: int = 1,
              save_interval: int = 0, save_dir: str = "logs/cmaes"):
        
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
