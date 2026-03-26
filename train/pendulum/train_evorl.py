import jax
import numpy as np
from evorl.evo.genome import Genome
from evorl.evo.population import Population
from evorl.evo import CMAES
from evorl.rl import TD3
from evorl.combined.evorl import EvoRL

from pendulum_jax import PendulumEnv

print("Setting up environment...")

env = PendulumEnv()

# Get environment dimensions
input_dim = env.obs_dim
output_dim = env.act_dim
print(f"Input dimensions: {input_dim}")
print(f"Output dimensions: {output_dim}")
print("Setting up population...")
genome = Genome(input_dim=input_dim, output_dim=output_dim, hidden_dims=(16,16))
pop    = Population(genome, environment=env, pop_size=100, repeat_times=10)

print("Setting up CMA-ES")
cmaes  = CMAES(pop, sigma0=0.1)

print("Setting up TD3")
td3 = TD3(env=env,
            n_envs=1,
            batch_size=128,
            actor_hidden=(16,16),
            critic_hidden=(128,128),
            smoothness_loss=True, 
            buffer_size=1_000_000,
            gradient_steps=200)

print("Setup EvoRL")
evorl = EvoRL(evo_pipeline=cmaes, rl_pipeline=td3, warmup_generations=100)

seed = np.random.randint(0, 2**31 - 1)
print(f"Random seed: {seed}")
key = jax.random.PRNGKey(seed)

print("Starting training...")
state, fitnesses = evorl.train(key, num_generations=1000, log_interval=50, eval_interval=50)