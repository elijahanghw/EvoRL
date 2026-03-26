import jax
import numpy as np
from evorl.evo.genome import Genome
from evorl.evo.population import Population
from evorl.evo import CMAES
from evorl.rl import TD3
from evorl.combined.evorl import EvoRL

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
genome = Genome(input_dim=input_dim, output_dim=output_dim, hidden_dims=(32,32,))
pop    = Population(genome, environment=env, pop_size=200, repeat_times=10)

print("Setting up CMA-ES")
cmaes  = CMAES(pop, sigma0=1)

print("Setting up TD3")
td3 = TD3(env=env,
            n_envs=1,
            batch_size=1024,
            actor_hidden=(64,64,64),
            critic_hidden=(64,64,64),
            smoothness_loss=False, 
            buffer_size=5_000_000,
            ou_theta = 0.15,
            ou_sigma = 0.1,
            # tau=0.001,
            gradient_steps=1000)

print("Setup EvoRL")
evorl = EvoRL(evo_pipeline=cmaes, rl_pipeline=td3, warmup_generations=500, store_repeat_times=1)

seed = np.random.randint(0, 2**31 - 1)
print(f"Random seed: {seed}")
key = jax.random.PRNGKey(seed)

print("Starting training...")
state, fitnesses = evorl.train(key, num_generations=2000, log_interval=10, eval_interval=100, n_eval_episodes=10)