import jax
import numpy as np
from evorl.evo.genome import Genome
from evorl.evo.population import Population
from evorl.evo import CMAES

from pendulum_jax import PendulumEnv

print("Setting up environment...")

env = PendulumEnv()

# Get environment dimensions
input_dim = env.obs_dim
output_dim = env.act_dim
print(f"Input dimensions: {input_dim}")
print(f"Output dimensions: {output_dim}")
print("Setting up population...")
genome = Genome(input_dim=input_dim, output_dim=output_dim, hidden_dims=(8,8,))
pop    = Population(genome, environment=env, pop_size=200, repeat_times=20)

print("Setting up CMA-ES")
cmaes  = CMAES(pop, sigma0=0.1)

seed = np.random.randint(0, 2**31 - 1)
print(f"Random seed: {seed}")
key = jax.random.PRNGKey(seed)

print("Starting evolution...")
state, fitnesses = cmaes.train(
    key,
    num_generations=10000,
    log_interval=50,
    save_interval=100,
    save_dir="logs/pendulum_cmaes",
)