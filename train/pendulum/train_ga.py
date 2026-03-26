import jax
import numpy as np
from evorl.evo.genome import Genome
from evorl.evo.population import Population
from evorl.evo.ga import GA

from pendulum_jax import PendulumEnv

print("Setting up environment...")

env = PendulumEnv()

# Get environment dimensions
input_dim = env.input_shape
output_dim = env.output_shape
# input_dim = env.obs_dim
# output_dim = env.act_dim
print(f"Input dimensions: {input_dim}")
print(f"Output dimensions: {output_dim}")

print("Setting up population...")
genome = Genome(input_dim=input_dim, output_dim=output_dim, hidden_dims=(8,))
pop    = Population(genome, environment=env, pop_size=500, repeat_times=20)

print("Setting up Genetic Algorithm")
ga  = GA(pop, elitism=10)

seed = np.random.randint(0, 2**31 - 1)
print(f"Random seed: {seed}")
key = jax.random.PRNGKey(seed)

print("Starting evolution...")
state, fitnesses = ga.train(key, num_generations=10000, log_interval=20)