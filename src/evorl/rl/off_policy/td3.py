import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import time
from flax.training.train_state import TrainState
from typing import Sequence, NamedTuple, Tuple

from evorl.rl.off_policy.model import *
from evorl.rl.off_policy.replay_buffer import ReplayBuffer, BufferState

class Transition(NamedTuple):
    obs:      jnp.ndarray
    action:   jnp.ndarray
    reward:   jnp.ndarray
    next_obs: jnp.ndarray
    done:     jnp.ndarray

class TD3TrainState(NamedTuple):
    actor_state:          TrainState
    actor_target_params:  dict
    critic1_state:         TrainState
    critic1_target_params: dict
    critic2_state:         TrainState
    critic2_target_params: dict
    update_step:           jnp.ndarray   # running count of gradient update calls
    last_p_loss:           jnp.ndarray   # most recent actor loss (held between delayed updates)

class OUNoise:
    """Ornstein-Uhlenbeck noise parameters (stateless — state lives in runner_state)."""
    def __init__(self, mu: float = 0.0, theta: float = 0.15, sigma: float = 0.2):
        self.mu    = mu
        self.theta = theta
        self.sigma = sigma

class TD3:
    def __init__(self,
                 # Environment properties
                 env,
                 n_envs: int = 100,
                 # Network architecture
                 actor_hidden: Sequence[int] = (16,16),
                 critic_hidden: Sequence[int] = (16,16),
                 # Optimization
                 lr_actor: float = 3e-4,
                 lr_critic: float = 1e-3,
                 policy_delay: int = 2,
                 # Replay buffer
                 buffer_size: int = 1e6,
                 learning_starts: int = 1_000,
                 batch_size: int = 256,
                 # RL
                 ou_theta: float = 1.0,
                 ou_sigma: float = 0.1,
                 target_noise_std: float = 0.2,
                 target_noise_clip: float = 0.5,
                 tau: float = 0.005,
                 gamma: float = 0.99,
                 initial_random_steps: int = 10_000,
                 gradient_steps: int = 100,
                 # Smooth action regularization
                 smoothness_loss: bool = True,
                 smooth_temporal_w:    float = 0.1,
                 smooth_spatial_w:     float = 0.5,
                 smooth_spatial_noise: float = 0.1,
                 ):
        
        self.env = env
        self.n_envs = n_envs
        self.policy_delay = policy_delay
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.gradient_steps = gradient_steps
        self.gamma = gamma
        self.tau = tau
        self.initial_random_steps = initial_random_steps
        self.learning_starts = learning_starts
        self.smoothness_loss = smoothness_loss
        self.smooth_temporal_w = smooth_temporal_w
        self.smooth_spatial_w = smooth_spatial_w
        self.smooth_spatial_noise = smooth_spatial_noise

        self.ou_noise = OUNoise(mu=0.0, theta=ou_theta, sigma=ou_sigma)
        self.target_noise_std = target_noise_std
        self.target_noise_clip = target_noise_clip

        # Create replay buffer
        state_dim  = env.obs_dim
        action_dim = env.act_dim
        self.replay_buffer = ReplayBuffer(state_dim=state_dim,
                                          action_dim=action_dim,
                                          max_size=int(buffer_size))

        self.env_max_steps = self.env.max_steps

        self.actor_net  = Actor(hidden_dims=actor_hidden,  output_dim=env.act_dim)
        self.critic1_net = Critic(hidden_dims=critic_hidden)
        self.critic2_net = Critic(hidden_dims=critic_hidden)

        self.actor_tx = optax.adam(lr_actor)
        self.critic1_tx = optax.adam(lr_critic)
        self.critic2_tx = optax.adam(lr_critic)

        # JIT functions
        self._jit_update = jax.jit(self.update_policy)
        self._jit_rollout = jax.jit(self.rollout, static_argnums=1)
        self._jit_update_epochs = jax.jit(self._update_epochs)

    def init_runner(self, rng: jnp.ndarray):
        rng, k_actor, k_critic1, k_critic2, k_env = jax.random.split(rng, 5)

        dummy_obs = jnp.zeros((self.env.obs_dim,))
        dummy_sa  = jnp.zeros((self.env.obs_dim + self.env.act_dim,))
        ou_state = jnp.zeros((self.n_envs, self.env.act_dim), dtype=jnp.float32)

        actor_params  = self.actor_net.init(k_actor,  dummy_obs)
        critic1_params = self.critic1_net.init(k_critic1, dummy_sa)
        critic2_params = self.critic2_net.init(k_critic2, dummy_sa)

        actor_state = TrainState.create(
            apply_fn=self.actor_net.apply,
            params=actor_params,
            tx=self.actor_tx,
        )
        critic1_state = TrainState.create(
            apply_fn=self.critic1_net.apply,
            params=critic1_params,
            tx=self.critic1_tx,
        )

        critic2_state = TrainState.create(
            apply_fn=self.critic2_net.apply,
            params=critic2_params,
            tx=self.critic2_tx,
        )

        train_state = TD3TrainState(
            actor_state=actor_state,
            actor_target_params=actor_params,
            critic1_state=critic1_state,
            critic1_target_params=critic1_params,
            critic2_state=critic2_state,
            critic2_target_params=critic2_params,
            update_step=jnp.int32(0),
            last_p_loss=jnp.float32(0.0),
        )

        reset_keys = jax.random.split(k_env, self.n_envs)
        obs, env_state = jax.vmap(self.env.env_reset)(reset_keys)

        buf_state = self.replay_buffer.init()

        return (train_state, env_state, obs, ou_state, rng, jnp.int32(0), buf_state)
    
    def _env_step(self, runner_state, unused):
        train_state, env_state, obs, ou_state, rng, step_count = runner_state
        rng, k_noise, k_step, k_random, k_reset = jax.random.split(rng, 5)

        noise = jax.random.normal(k_noise, ou_state.shape)
        new_ou_state = (
            ou_state
            + self.ou_noise.theta * (self.ou_noise.mu - ou_state)
            + self.ou_noise.sigma * noise
        )

        actor_actions = train_state.actor_state.apply_fn(train_state.actor_state.params, obs)
        actor_actions = jnp.clip(actor_actions + new_ou_state, -1.0, 1.0)
        random_actions = jax.random.uniform(k_random, (self.n_envs, self.env.act_dim), minval=-1.0, maxval=1.0)
        actions = jnp.where(step_count < self.initial_random_steps, random_actions, actor_actions)

        step_keys = jax.random.split(k_step, self.n_envs)
        next_obs, next_env_state, rewards, dones, _ = jax.vmap(self.env.env_step)(
            step_keys, env_state, actions
        )

        # Separate truncation (timeout) from true termination (crash).
        # Only true terminations should zero out the critic bootstrap.
        truncated   = next_env_state['step_count'] >= self.env.max_steps
        terminated  = dones & ~truncated   # crash/collision only

        # Auto-reset: skip the vmap(env_reset) entirely when no env has finished
        reset_keys = jax.random.split(k_reset, self.n_envs)

        def do_reset(_):
            r_obs, r_state = jax.vmap(self.env.env_reset)(reset_keys)
            new_obs   = jnp.where(dones[:, None], r_obs, next_obs)
            new_state = jax.tree.map(
                lambda r, s: jnp.where(dones.reshape((-1,) + (1,) * (r.ndim - 1)), r, s),
                r_state, next_env_state,
            )
            return new_obs, new_state

        def skip_reset(_):
            return next_obs, next_env_state

        final_obs, final_env_state = jax.lax.cond(
            dones.any(), do_reset, skip_reset, operand=None
        )

        # Reset OU state for envs that just finished an episode
        new_ou_state = jnp.where(dones[:, None], jnp.zeros_like(new_ou_state), new_ou_state)

        transition = Transition(obs=obs, action=actions, reward=rewards,
                                next_obs=final_obs, done=terminated)
        runner_state = (train_state, final_env_state, final_obs, new_ou_state, rng, step_count + self.n_envs)
        return runner_state, transition
    
    def update_policy(self, train_state: TD3TrainState, batch: Transition, rng: jnp.ndarray):
        rng, spatial_key, action_key = jax.random.split(rng, 3)

        obs      = batch.obs
        actions  = batch.action
        rewards  = batch.reward.reshape(-1, 1)
        next_obs = batch.next_obs
        dones    = batch.done.reshape(-1, 1)

        # Twin Critic update
        next_actions = train_state.actor_state.apply_fn(train_state.actor_target_params, next_obs)

        # Target policy smoothing by adding clipped action noise
        action_noise = jnp.clip(jax.random.normal(action_key, next_actions.shape) * self.target_noise_std, -self.target_noise_clip, self.target_noise_clip)
        next_actions = jnp.clip(next_actions + action_noise, -1, 1)

        # Predict next_q based on noisy action
        next_q1 = train_state.critic1_state.apply_fn(
            train_state.critic1_target_params,
            jnp.concatenate([next_obs, next_actions], axis=-1)
        )

        next_q2 = train_state.critic2_state.apply_fn(
            train_state.critic2_target_params,
            jnp.concatenate([next_obs, next_actions], axis=-1)
        )
        # Choose smaller of the 2 predicted next_q
        next_q = jnp.minimum(next_q1, next_q2)
        
        target_q = jax.lax.stop_gradient(
            rewards + self.gamma * (1.0 - dones) * next_q
        )

        def critic1_loss_fn(critic1_params):
            q = train_state.critic1_state.apply_fn(critic1_params, jnp.concatenate([obs, actions], axis=-1))
            return jnp.mean((q - target_q) ** 2)

        v1_loss, critic1_grads = jax.value_and_grad(critic1_loss_fn)(
            train_state.critic1_state.params
        )
        new_critic1_state = train_state.critic1_state.apply_gradients(grads=critic1_grads)

        def critic2_loss_fn(critic2_params):
            q = train_state.critic2_state.apply_fn(critic2_params, jnp.concatenate([obs, actions], axis=-1))
            return jnp.mean((q - target_q) ** 2)

        v2_loss, critic2_grads = jax.value_and_grad(critic2_loss_fn)(
            train_state.critic2_state.params
        )
        new_critic2_state = train_state.critic2_state.apply_gradients(grads=critic2_grads)

        # Actor update (delayed)
        def actor_loss_fn(actor_params):
            policy_actions = train_state.actor_state.apply_fn(actor_params, obs)
            q = train_state.critic1_state.apply_fn(
                new_critic1_state.params,
                jnp.concatenate([obs, policy_actions], axis=-1)
            )
            policy_loss = -q.mean()

            if self.smoothness_loss:
                # Temporal smoothness
                next_policy_actions = train_state.actor_state.apply_fn(actor_params, next_obs)
                L_t = jnp.mean(jnp.sum((policy_actions - next_policy_actions) ** 2, axis=-1))

                # Spatial smoothness
                perturbed = obs + jax.random.normal(spatial_key, obs.shape) * self.smooth_spatial_noise
                perturbed_actions = train_state.actor_state.apply_fn(actor_params, perturbed)
                L_s = jnp.mean(jnp.sum((policy_actions - perturbed_actions) ** 2, axis=-1))

                policy_loss = policy_loss + self.smooth_temporal_w * L_t + self.smooth_spatial_w * L_s

            return policy_loss

        update_step = train_state.update_step

        def do_actor_update(_):
            p_loss, actor_grads = jax.value_and_grad(actor_loss_fn)(
                train_state.actor_state.params
            )
            new_actor_state = train_state.actor_state.apply_gradients(grads=actor_grads)

            new_actor_target = jax.tree.map(
                lambda t, o: self.tau * o + (1 - self.tau) * t,
                train_state.actor_target_params, new_actor_state.params,
            )
            new_critic1_target = jax.tree.map(
                lambda t, o: self.tau * o + (1 - self.tau) * t,
                train_state.critic1_target_params, new_critic1_state.params,
            )
            new_critic2_target = jax.tree.map(
                lambda t, o: self.tau * o + (1 - self.tau) * t,
                train_state.critic2_target_params, new_critic2_state.params,
            )
            return new_actor_state, new_actor_target, new_critic1_target, new_critic2_target, p_loss

        def skip_actor_update(_):
            return (
                train_state.actor_state,
                train_state.actor_target_params,
                train_state.critic1_target_params,
                train_state.critic2_target_params,
                train_state.last_p_loss,
            )

        new_actor_state, new_actor_target, new_critic1_target, new_critic2_target, p_loss = jax.lax.cond(
            update_step % self.policy_delay == 0,
            do_actor_update,
            skip_actor_update,
            operand=None,
        )

        new_train_state = TD3TrainState(
            actor_state=new_actor_state,
            actor_target_params=new_actor_target,
            critic1_state=new_critic1_state,
            critic1_target_params=new_critic1_target,
            critic2_state=new_critic2_state,
            critic2_target_params=new_critic2_target,
            update_step=update_step + jnp.int32(1),
            last_p_loss=p_loss,
        )
        return new_train_state, {"v1_loss": v1_loss, "v2_loss": v2_loss, "p_loss": p_loss}
    
    def rollout(self, runner_state, num_steps: int):
        return jax.lax.scan(self._env_step, runner_state, None, num_steps)

    def _update_epochs(self, train_state: TD3TrainState, buf: BufferState,
                       n_updates: int, rng: jnp.ndarray):
        """Run n_updates gradient steps inside a single JIT call via fori_loop."""

        def one_update(i, carry):
            ts, rng = carry
            rng, k_sample, k_update = jax.random.split(rng, 3)
            obs_b, act_b, rew_b, nobs_b, done_b = ReplayBuffer.sample(buf, self.batch_size, k_sample)
            batch = Transition(obs=obs_b, action=act_b, reward=rew_b,
                               next_obs=nobs_b, done=done_b)
            ts, _ = self.update_policy(ts, batch, k_update)
            return ts, rng

        train_state, rng = jax.lax.fori_loop(0, n_updates, one_update, (train_state, rng))

        # One final update to capture metrics for logging
        rng, k_sample, k_update = jax.random.split(rng, 3)
        obs_b, act_b, rew_b, nobs_b, done_b = ReplayBuffer.sample(buf, self.batch_size, k_sample)
        batch = Transition(obs=obs_b, action=act_b, reward=rew_b,
                           next_obs=nobs_b, done=done_b)
        train_state, metrics = self.update_policy(train_state, batch, k_update)
        return train_state, metrics

    def evaluate(self, runner_state, n_episodes: int = 10):
        train_state = runner_state[0]
        keys = jax.random.split(jax.random.PRNGKey(0), n_episodes)

        def single_episode(key):
            key, reset_key = jax.random.split(key)
            obs, env_state = self.env.env_reset(reset_key)

            def step_fn(carry, _):
                obs, env_state, cumulative_reward, done, key = carry
                key, step_key = jax.random.split(key)
                action = train_state.actor_state.apply_fn(train_state.actor_state.params, obs)
                action = jnp.clip(action, -1.0, 1.0)
                next_obs, next_env_state, reward, step_done, _ = self.env.env_step(step_key, env_state, action)
                reward = jnp.where(done, 0.0, reward)
                cumulative_reward = cumulative_reward + reward
                done = done | step_done
                return (next_obs, next_env_state, cumulative_reward, done, key), None

            (_, _, total_reward, _, _), _ = jax.lax.scan(
                step_fn, (obs, env_state, jnp.float32(0.0), jnp.bool_(False), key),
                None, length=self.env.max_steps
            )
            return total_reward

        returns = jax.jit(jax.vmap(single_episode))(keys)
        return float(returns.mean())

    def train_chunk(self, runner_state, rng: jnp.ndarray, num_steps: int = 200):
        train_state, env_state, obs, ou_state, env_rng, step_count, buf_state = runner_state

        t0 = time.perf_counter()

        # Collect num_steps × n_envs transitions (entirely on-device)
        rollout_state, traj_batch = self._jit_rollout(
            (train_state, env_state, obs, ou_state, env_rng, step_count), num_steps
        )
        train_state, env_state, obs, ou_state, env_rng, step_count = rollout_state

        # Push trajectory into the on-device replay buffer (no host transfer)
        T = num_steps
        N = self.n_envs
        buf_state = ReplayBuffer.add_batch(
            buf_state,
            traj_batch.obs.reshape(T * N, -1),
            traj_batch.action.reshape(T * N, -1),
            traj_batch.reward.reshape(T * N),
            traj_batch.next_obs.reshape(T * N, -1),
            traj_batch.done.reshape(T * N),
        )

        steps_collected = T * N
        elapsed = time.perf_counter() - t0
        fps = steps_collected / elapsed if elapsed > 0 else float("nan")

        metrics = {
            "steps_collected": steps_collected,
            "fps": fps,
            "v1_loss": float("nan"),
            "v2_loss": float("nan"),
            "p_loss": float("nan"),
        }

        # Gradient updates
        if int(buf_state.size) > self.learning_starts:
            rng, k_update = jax.random.split(rng)
            train_state, update_metrics = self._jit_update_epochs(
                train_state, buf_state, self.gradient_steps, k_update
            )
            metrics.update({k: float(v) for k, v in update_metrics.items()})

        return (train_state, env_state, obs, ou_state, env_rng, step_count, buf_state), metrics
    

    def train(self, rng: jnp.ndarray, total_steps: int, steps_per_chunk: int = 200):
        rng, init_key = jax.random.split(rng)
        runner_state  = self.init_runner(init_key)

        n_chunks = total_steps // (steps_per_chunk * self.n_envs)
        current_step = 0

        for chunk in range(n_chunks):
            rng, chunk_key = jax.random.split(rng)
            runner_state, metrics = self.train_chunk(runner_state, chunk_key, steps_per_chunk)
            current_step += metrics["steps_collected"]
            print(
                f"Chunk {chunk+1}/{n_chunks} | Steps: {current_step} | "
                f"FPS: {metrics['fps']:8.0f} | "
                f"V1 Loss: {metrics['v1_loss']:.4f} | "
                f"V2 Loss: {metrics['v2_loss']:.4f} | "
                f"P Loss: {metrics['p_loss']:.4f}"
            )

            if chunk % 10 == 0:
                eval_return = self.evaluate(runner_state)
                print(f"Eval return: {eval_return:.2f}")

        return runner_state