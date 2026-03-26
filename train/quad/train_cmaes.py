import jax
import numpy as np
from evorl.evo.genome import Genome
from evorl.evo.population import Population
from evorl.evo.cmaes import CMAES

from real_quad_env_jax import QuadcopterRacingEnv

print("Setting up environment...")
env = QuadcopterRacingEnv(
    max_steps=1000,       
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
print("Setting up population...")
genome = Genome(input_dim=input_dim, output_dim=output_dim, hidden_dims=(64,64,))
pop    = Population(genome, environment=env, pop_size=200, repeat_times=10)

print("Setting up CMA-ES")
cmaes  = CMAES(pop, sigma0=1)

seed = np.random.randint(0, 2**31 - 1)
print(f"Random seed: {seed}")
key = jax.random.PRNGKey(seed)

print("Starting evolution...")
state, fitnesses = cmaes.train(
    key,
    num_generations=10000,
    log_interval=50,
    save_interval=100,
    save_dir="logs/quad_cmaes",
)