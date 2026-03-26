import jax
import jax.numpy as jnp
# from functools import partial


class Population:
    def __init__(self,
                 genome_class,
                 environment,
                 pop_size: int = 100,
                 off_size: int = 100,
                 repeat_times: int = 1,
                 weight_init_mean: float = 0.0,
                 weight_init_std: float = 1.0,
                 weight_lower_bound: float = -5.0,
                 weight_upper_bound: float = 5.0,
                 bias_init_mean: float = 0.0,
                 bias_init_std: float = 1.0,
                 bias_lower_bound: float = -5.0,
                 bias_upper_bound: float = 5.0):

        self.genome_class = genome_class
        self.environment = environment
        self.pop_size = pop_size
        self.off_size = off_size
        self.repeat_times = repeat_times
        self.weight_init_mean = weight_init_mean
        self.weight_init_std = weight_init_std
        self.weight_lower_bound = weight_lower_bound
        self.weight_upper_bound = weight_upper_bound
        self.bias_init_mean = bias_init_mean
        self.bias_init_std = bias_init_std
        self.bias_lower_bound = bias_lower_bound
        self.bias_upper_bound = bias_upper_bound

        self.pop = None   # shape: (pop_size, genome_length)

        # Build JIT-compiled evaluation kernels once at construction time.
        # All shapes and hyperparameters are baked in via closure — no
        # retracing on subsequent calls with the same array shapes.
        self._jit_evaluate_individual = jax.jit(self._evaluate_individual_impl)
        self._jit_evaluate_population = jax.jit(self._evaluate_population_impl)

        # collect_transitions controls whether evaluate_population also
        # returns the full (obs, action, reward, next_obs, done) trajectories.
        # Set to True when using EvoRL to feed a replay buffer.
        self.collect_transitions = False

    def create_population(self, randkey):
        num_weights = self.genome_class.num_weights
        num_biases  = self.genome_class.num_biases

        keys = jax.random.split(randkey, self.pop_size)

        def init_individual(key):
            k_w, k_b = jax.random.split(key)
            weights = (jax.random.normal(k_w, (num_weights,)) * self.weight_init_std
                       + self.weight_init_mean)
            weights = jnp.clip(weights, self.weight_lower_bound, self.weight_upper_bound)
            biases  = (jax.random.normal(k_b, (num_biases,)) * self.bias_init_std
                       + self.bias_init_mean)
            biases  = jnp.clip(biases, self.bias_lower_bound, self.bias_upper_bound)
            return jnp.concatenate([weights, biases])

        self.pop = jax.vmap(init_individual)(keys)

    def evaluate_population(self, randkey):
        return self._jit_evaluate_population(self.pop, randkey)

    def _evaluate_population_impl(self, pop, randkey):
        keys = jax.random.split(randkey, self.pop_size)
        # vmap over (individual, key) pairs
        fitnesses, transitions = jax.vmap(self._evaluate_individual_impl)(pop, keys)
        if self.collect_transitions:
            return fitnesses, transitions
        return fitnesses

    def evaluate_individual(self, genome, randkey):
        return self._jit_evaluate_individual(genome, randkey)

    def _evaluate_individual_impl(self, genome, randkey):
        env = self.environment
        genome_cls = self.genome_class

        # Split one key per episode repeat
        episode_keys = jax.random.split(randkey, self.repeat_times)

        def run_episode(key):
            obs, env_state = env.env_reset(key)

            def step_fn(carry, _):
                obs, env_state, cumulative_reward, episode_done, key = carry
                key, k_step, k_reset = jax.random.split(key, 3)

                action = genome_cls.forward(genome, obs)

                next_obs, next_env_state, reward, done, _ = env.env_step(
                    k_step, env_state, action
                )

                # Separate truncation (timeout) from true termination (crash).
                # Only true terminations should zero out the critic bootstrap.
                # Timeouts are truncations — the future still has value.
                truncated   = next_env_state['step_count'] >= env.max_steps
                terminated  = done & ~truncated   # crash/collision only

                # Auto-reset: when done, replace next_obs/next_env_state with a
                # fresh reset so the next obs fed to the critic is a valid start state.
                reset_obs, reset_env_state = env.env_reset(k_reset)
                final_obs = jnp.where(done, reset_obs, next_obs)
                final_env_state = jax.tree.map(
                    lambda r, s: jnp.where(done, r, s),
                    reset_env_state, next_env_state,
                )

                # Mask reward for steps that occur after the episode has ended
                reward = jnp.where(episode_done, 0.0, reward)
                cumulative_reward = cumulative_reward + reward
                new_episode_done = episode_done | done

                transition = (obs, action, reward, final_obs, terminated)
                return (final_obs, final_env_state, cumulative_reward, new_episode_done, key), transition

            init_carry = (obs, env_state, jnp.float32(0.0), jnp.bool_(False), key)
            (_, _, total_reward, _, _), transitions = jax.lax.scan(
                step_fn, init_carry, None, length=env.max_steps
            )
            return total_reward, transitions

        # vmap over all episode keys — fully parallel across repeats
        all_rewards, all_transitions = jax.vmap(run_episode)(episode_keys)
        fitness = all_rewards.mean()
        obs_t, act_t, rew_t, nobs_t, done_t = all_transitions
        transitions = {
            "obs":      obs_t,    # (repeat_times, max_steps, obs_dim)
            "action":   act_t,    # (repeat_times, max_steps, act_dim)
            "reward":   rew_t,    # (repeat_times, max_steps)
            "next_obs": nobs_t,   # (repeat_times, max_steps, obs_dim)
            "done":     done_t,   # (repeat_times, max_steps)
        }
        return fitness, transitions
