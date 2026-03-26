import jax
import numpy as np
from evorl.rl import DDPG

from real_quad_env_jax import QuadcopterRacingEnv

print("Setting up environment...")

env = QuadcopterRacingEnv(
    max_step=1000,       
    dt=0.01,             
    gates_ahead=1,      
    motor_limit=1.0, 
    initialize_at_random_gate=True,
    randomization=0.3,
    vel_observations=True
)

# Get environment dimensions
input_dim = env.obs_dim
output_dim = env.act_dim
print(f"Input dimensions: {input_dim}")
print(f"Output dimensions: {output_dim}")
print("Setting up DDPG...")

ddpg = DDPG(env=env,
            n_envs=100,
            batch_size=5000,
            actor_hidden=(64,64,64),
            critic_hidden=(64,64,64),
            smoothness_loss=False, 
            buffer_size=1_000_000)

seed = np.random.randint(0, 2**31 - 1)
print(f"Random seed: {seed}")
key = jax.random.PRNGKey(seed)
key, subkey = jax.random.split(key)

print("Starting training...")
ddpg.train(rng=key, total_steps=100_000_000, steps_per_chunk=1000)