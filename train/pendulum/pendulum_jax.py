from __future__ import annotations

import jax
import jax.numpy as jnp


class PendulumEnv:

    def __init__(
        self,
        m: float = 1.0,
        l: float = 1.0,
        g: float = 9.81,
        dt: float = 0.05,
        max_torque: float = 2.0,
        max_speed: float = 8.0,
        max_steps: int = 200,
        init_noise_balance: float = 0.1,
    ):
        self.m = float(m)
        self.l = float(l)
        self.g = float(g)
        self.dt = float(dt)
        self.max_torque = float(max_torque)
        self.max_speed = float(max_speed)
        self.max_steps = int(max_steps)
        self.init_noise_balance = float(init_noise_balance)

        # derived
        self._inertia = self.m * self.l ** 2  # I = m l²

        # spaces
        self.obs_dim = 3   # [cos(theta), sin(theta), dtheta]
        self.act_dim = 1   # scalar torque


    def _dynamics(self, world_state: jnp.ndarray, torque: jnp.ndarray) -> jnp.ndarray:
        theta, dtheta = world_state[0], world_state[1]
 
        dtheta_new = dtheta + (3 * self.g / (2 * self.l) * jnp.sin(theta) + 3.0 / (self.m * self.l**2) * torque) * self.dt
        dtheta_new = jnp.clip(dtheta_new, -self.max_speed, self.max_speed)
        theta_new  = theta + dtheta_new * self.dt
 
        return jnp.array([theta_new, dtheta_new], dtype=jnp.float32)

    def _get_observation(self, env_state: dict) -> jnp.ndarray:
        theta, dtheta = env_state['world_state'][0], env_state['world_state'][1]
        return jnp.array([
            jnp.cos(theta),
            jnp.sin(theta),
            dtheta,
        ], dtype=jnp.float32)

    def _compute_reward(
        self,
        world_state: jnp.ndarray,
        torque: jnp.ndarray,
    ) -> jnp.ndarray:

        theta, dtheta = angle_normalize(world_state[0]), world_state[1]
        r = -(theta**2 + 0.1*dtheta**2 + 0.001*torque**2)
        return r

    def env_reset(self, randkey: jax.random.PRNGKey):
        k_theta, k_dtheta = jax.random.split(randkey, 2)
 
        theta  = jax.random.uniform(k_theta, minval=-jnp.pi, maxval=jnp.pi)
        dtheta = jax.random.uniform(k_dtheta, minval=-1, maxval=1)
 
        world_state = jnp.array([theta, dtheta], dtype=jnp.float32)
 
        env_state = {
            'world_state': world_state,
            'step_count':  jnp.zeros((), dtype=jnp.int32)
        }
 
        obs = self._get_observation(env_state)
        return obs, env_state

    def env_step(self, randkey: jax.random.PRNGKey, env_state: dict, action: jnp.ndarray):

            world_state = env_state['world_state']
            step_count  = env_state['step_count']
    
            # Scale normalised action → physical torque
            action = jnp.asarray(action, dtype=jnp.float32).reshape(())
            torque = action * self.max_torque

            torque  = jnp.clip(torque, -self.max_torque, self.max_torque)
    
            # Physics step
            new_world_state = self._dynamics(world_state, torque)
    
            # Reward (evaluated on current state and action, before dynamics step)
            reward = self._compute_reward(new_world_state, torque)
    
            # Termination
            new_step = step_count + 1
            done = new_step >= self.max_steps
    
            new_env_state = {
                'world_state': new_world_state,
                'step_count':  new_step
            }
    
            obs = self._get_observation(new_env_state)
            return obs, new_env_state, reward, done, {}


def angle_normalize(x):
    return ((x + jnp.pi) % (2 * jnp.pi)) - jnp.pi

def make_jit_fns(env: PendulumEnv):
    """
    Return jit-compiled (reset, step) tied to a specific env instance.
    Useful when you want to avoid retracing overhead in a training loop.
    """
    jit_reset = jax.jit(env.reset)
    jit_step  = jax.jit(env.step)
    return jit_reset, jit_step