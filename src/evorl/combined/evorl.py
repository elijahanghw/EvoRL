"""
EvoRL — Evolution + Off-Policy Reinforcement Learning.

The evolutionary algorithm drives all environment interaction.
After each generation the collected transitions are stored in the RL
algorithm's replay buffer, and the RL policy is trained purely from
that buffer — the RL agent never rolls out in the environment itself.

Flow per generation
-------------------
1.  evo.step  — ask / evaluate (rollout_population) / tell
    → fitnesses  (pop_size,)
    → transitions: obs, action, reward, next_obs, done
       each shaped  (pop_size, repeat_times, max_steps, ...)
2.  flatten transitions to (N, ...) and push into rl.replay_buffer
3.  if buffer is warm enough:
        run  n_updates  RL gradient steps (no RL rollout)
"""

import jax
import jax.numpy as jnp
import time

from evorl.rl.off_policy.replay_buffer import ReplayBuffer


class EvoRL:
    def __init__(self,
                 evo_pipeline,
                 rl_pipeline,
                 warmup_generations: int = 0,
                 store_repeat_times: int = None,
                 ):
        self.evo = evo_pipeline
        self.rl  = rl_pipeline
        self.warmup_generations = warmup_generations
        # How many of the repeat_times episodes to push into the buffer.
        # Defaults to 1 so we don't flood the buffer with correlated data.
        # Set to None to store all repeats.
        self.store_repeat_times = store_repeat_times

    def init(self, randkey):
        k_evo, k_rl = jax.random.split(randkey)

        evo_state = self.evo.init(k_evo)

        # We only need the actor/critic train_state and the replay buffer
        # state from the RL runner.  We deliberately do NOT call init_runner
        # because that also resets env state and we do not use env rollouts
        # on the RL side.  Instead we re-use the RL runner init just for the
        # network parameters and the buffer, then discard the env state.
        full_runner_state = self.rl.init_runner(k_rl)
        train_state = full_runner_state[0]
        buf_state   = full_runner_state[-1]
        rl_state    = (train_state, buf_state)

        # Enable transition collection in the population's evaluate step.
        self.evo.population.collect_transitions = True

        total_steps = 0
        generation  = 0

        return evo_state, rl_state, total_steps, generation

    def step(self, evo_state, rl_state, total_steps: int, generation: int, randkey):
        """
        Run one full generation:

        1.  Evo ask + population evaluation (collect transitions) + evo tell.
        2.  Push all transitions into the RL replay buffer.
        3.  Run RL gradient updates (no environment rollout on the RL side).

        Parameters
        ----------
        evo_state   : dict
        rl_state    : (TD3TrainState, BufferState)
        total_steps : int — running count of transitions inserted so far
                            (Python int, never transferred from device)
        generation  : int — 0-based generation counter
        randkey     : JAX PRNGKey

        Returns
        -------
        new_evo_state  : dict
        new_rl_state   : (TD3TrainState, BufferState)
        new_total_steps: int
        new_generation : int
        info : dict
            ``fitnesses``, ``steps_collected``, and RL loss metrics.
        """
        k_ask, k_rollout, k_rl = jax.random.split(randkey, 3)

        train_state, buf_state = rl_state
        population = self.evo.population

        # ---- 1a. Evo: ask (sample offspring) ----------------------------- #
        offspring = self.evo.ask(evo_state, k_ask)
        population.pop = offspring

        # ---- 1b. Evaluate + collect transitions -------------------------- #
        fitnesses, transitions = population.evaluate_population(k_rollout)

        # ---- 1c. Evo: tell (update distribution) ------------------------- #
        new_evo_state = self.evo.tell(evo_state, offspring, fitnesses)

        # ---- 2. Push transitions into the RL replay buffer --------------- #
        # transitions shapes: (pop_size, repeat_times, max_steps, ...)
        pop_size     = offspring.shape[0]
        repeat_times = population.repeat_times
        max_steps    = population.environment.max_steps

        # Optionally store only the first `store_repeat_times` repeats per
        # individual to avoid flooding the buffer with correlated episodes.
        n_store = self.store_repeat_times if self.store_repeat_times is not None else repeat_times
        n_store = min(n_store, repeat_times)

        N = pop_size * n_store * max_steps

        obs      = transitions["obs"][:, :n_store].reshape(N, -1)
        action   = transitions["action"][:, :n_store].reshape(N, -1)
        reward   = transitions["reward"][:, :n_store].reshape(N)
        next_obs = transitions["next_obs"][:, :n_store].reshape(N, -1)
        done     = transitions["done"][:, :n_store].reshape(N)

        buf_state = ReplayBuffer.add_batch(
            buf_state, obs, action, reward, next_obs, done
        )

        steps_collected = N
        total_steps     = total_steps + steps_collected
        generation      = generation + 1

        # ---- 3. RL gradient updates -------------------------------------- #
        metrics = {
            "fitnesses":        fitnesses,
            "steps_collected":  steps_collected,
            "v1_loss":          float("nan"),
            "v2_loss":          float("nan"),
            "p_loss":           float("nan"),
        }

        # Use Python-side counters — no device-to-host sync needed.
        rl_warm = (generation > self.warmup_generations and
                   total_steps > self.rl.learning_starts)
        if rl_warm:
            k_rl, k_upd = jax.random.split(k_rl)
            train_state, update_metrics = self.rl._jit_update_epochs(
                train_state, buf_state, self.rl.gradient_steps, k_upd
            )
            metrics.update({k: float(v) for k, v in update_metrics.items()})

        new_rl_state = (train_state, buf_state)
        return new_evo_state, new_rl_state, total_steps, generation, metrics

    def evaluate_rl(self, rl_state, n_episodes: int = 10) -> float:
        """
        Evaluate the current RL actor policy (no exploration noise).

        Parameters
        ----------
        rl_state   : (train_state, buf_state)
        n_episodes : int

        Returns
        -------
        mean episode return across n_episodes (float)
        """
        train_state, _ = rl_state
        # rl.evaluate expects runner_state with train_state at index 0
        return self.rl.evaluate((train_state,), n_episodes=n_episodes)

    # ---------------------------------------------------------------------- #
    # Convenience training loop                                                #
    # ---------------------------------------------------------------------- #

    def train(self, randkey, num_generations: int, log_interval: int = 10,
              eval_interval: int = 10, n_eval_episodes: int = 10):
        """
        Run the full EvoRL training loop.

        Parameters
        ----------
        randkey          : JAX PRNGKey
        num_generations  : int
        log_interval     : int — print training stats every N generations
        eval_interval    : int — evaluate the RL policy every N generations
                                 (set to 0 to disable)
        n_eval_episodes  : int — number of episodes used for RL policy evaluation

        Returns
        -------
        evo_state, rl_state
        """
        randkey, init_key = jax.random.split(randkey)
        evo_state, rl_state, total_steps, generation = self.init(init_key)

        pop_size     = self.evo.population.pop_size
        repeat_times = self.evo.population.repeat_times
        max_steps    = self.evo.population.environment.max_steps
        steps_per_gen = pop_size * repeat_times * max_steps

        for gen in range(num_generations):
            randkey, step_key = jax.random.split(randkey)
            t0 = time.perf_counter()
            evo_state, rl_state, total_steps, generation, info = self.step(
                evo_state, rl_state, total_steps, generation, step_key
            )
            elapsed = time.perf_counter() - t0
            fps = steps_per_gen / elapsed if elapsed > 0 else float("nan")

            if gen % log_interval == 0 or gen == num_generations - 1:
                fits = info["fitnesses"]
                print(
                    f"Gen {gen+1:4d}/{num_generations} | "
                    f"Fit max: {float(fits.max()):8.3f}  "
                    f"mean: {float(fits.mean()):8.3f} | "
                    f"Steps: {info['steps_collected']:6d} | "
                    f"FPS: {fps:8.0f} | "
                    f"V1: {info['v1_loss']:.4f}  "
                    f"V2: {info['v2_loss']:.4f}  "
                    f"P: {info['p_loss']:.4f}"
                )

            rl_warm = (generation > self.warmup_generations and
                   total_steps > self.rl.learning_starts)

            if eval_interval > 0 and (gen % eval_interval == 0 or gen == num_generations - 1) and rl_warm:
                rl_return = self.evaluate_rl(rl_state, n_episodes=n_eval_episodes)
                print(f"  └─ RL eval return: {rl_return:.3f}")

        return evo_state, rl_state