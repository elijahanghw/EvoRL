import jax
import numpy as np
from evorl.rl import TD3

from pendulum_jax import PendulumEnv

print("Setting up environment...")

env = PendulumEnv()

# Get environment dimensions
input_dim = env.obs_dim
output_dim = env.act_dim
print(f"Input dimensions: {input_dim}")
print(f"Output dimensions: {output_dim}")
print("Setting up TD3...")

td3 = TD3(env=env,
            n_envs=4,
            batch_size=128,
            actor_hidden=(128,128),
            critic_hidden=(128,128),
            smoothness_loss=True, 
            buffer_size=100_000,
            gradient_steps=100)

seed = np.random.randint(0, 2**31 - 1)
print(f"Random seed: {seed}")
key = jax.random.PRNGKey(seed)
key, subkey = jax.random.split(key)

print("Starting training...")
td3.train(rng=key, total_steps=100_000, steps_per_chunk=200)