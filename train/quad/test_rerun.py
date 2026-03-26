import jax
import jax.numpy as jnp
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from evorl.evo.genome import Genome
from real_quad_env_jax import QuadcopterRacingEnv, GATE_POS, GATE_YAW

# --------------------------------------------------------------------------- #
# Rerun init                                                                   #
# --------------------------------------------------------------------------- #
rr.init("quad_trajectory")
rr.save("quad_trajectory.rrd")

# Optional: set up a nice layout
rr.send_blueprint(
    rrb.Vertical(
        rrb.Spatial3DView(origin="/world", name="3D Trajectory"),
        rrb.Horizontal(
            rrb.TimeSeriesView(origin="/metrics", name="Metrics"),
            rrb.TimeSeriesView(origin="/actions", name="Actions"),
        ),
    )
)

# --------------------------------------------------------------------------- #
# Env + genome setup (unchanged)                                               #
# --------------------------------------------------------------------------- #
env = QuadcopterRacingEnv(
    max_steps=1000, dt=0.01, gates_ahead=1, motor_limit=1.0,
    initialize_at_random_gate=False, randomization=0.0, vel_observations=True
)

genome, params = Genome.load(
    "./logs/quad_cmaes_3_hidden_64_neurons_2/best_genome_final.npy",
    input_dim=env.obs_dim, output_dim=env.act_dim,
    hidden_dims=(64, 64, 64),
)

# --------------------------------------------------------------------------- #
# Rollout (unchanged)                                                          #
# --------------------------------------------------------------------------- #
@jax.jit
def rollout(genome_params, key):
    obs, env_state = env.env_reset(key)

    def step_fn(carry, _):
        obs, env_state, cumulative_reward, done, key = carry
        key, subkey = jax.random.split(key)
        action = genome.forward(genome_params, obs)
        next_obs, next_env_state, reward, step_done, _ = env.env_step(subkey, env_state, action)
        reward = jnp.where(done, 0.0, reward)
        cumulative_reward = cumulative_reward + reward
        done = done | step_done
        world_state = env_state["world_state"]
        return (next_obs, next_env_state, cumulative_reward, done, key), (world_state, action, reward)

    init_carry = (obs, env_state, jnp.float32(0.0), jnp.bool_(False), key)
    (_, final_env_state, total_reward, _, _), (world_states, actions, rewards) = jax.lax.scan(
        step_fn, init_carry, None, length=env.max_steps
    )
    return total_reward, world_states, actions, rewards, final_env_state

key = jax.random.PRNGKey(0)
print("Compiling rollout...")
total_reward, world_states, actions, rewards, final_env_state = rollout(params, key)
total_reward.block_until_ready()
print("Done.")

positions = np.array(world_states[:, 0:3])   # (T, 3)
actions_np = np.array(actions)               # (T, act_dim)
rewards_np = np.array(rewards)               # (T,)
gates_passed = int(final_env_state["num_gates_passed"])
print(f"Total reward: {float(total_reward):.3f},  gates passed: {gates_passed}")

# --------------------------------------------------------------------------- #
# Log static geometry — gates                                                  #
# --------------------------------------------------------------------------- #
GATE_HALF = 0.75
gate_pos_np = np.array(GATE_POS)
gate_yaw_np = np.array(GATE_YAW)

# Log gates as 3D boxes (thin in the direction the drone flies through)
for i, (pos, yaw) in enumerate(zip(gate_pos_np, gate_yaw_np)):
    # Gate frame: normal direction is through the gate
    normal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    # Rerun box: half-sizes in local frame (width, thickness, height)
    rr.log(
        f"/world/gates/gate_{i}",
        rr.Boxes3D(
            centers=[pos],
            half_sizes=[[0.05, GATE_HALF, GATE_HALF]],  # thin in normal direction
            rotations=rr.RotationAxisAngle(axis=[0, 0, 1], angle=float(yaw)),
            colors=[[255, 165, 0, 180]],
            labels=[str(i)],
        ),
        static=True,  # gates don't change over time
    )

# --------------------------------------------------------------------------- #
# Log trajectory step-by-step with timestamps                                 #
# --------------------------------------------------------------------------- #
cumulative_reward = 0.0

for step in range(len(positions)):
    rr.set_time("step", sequence=step)
    rr.set_time("sim_time", duration=step * env.dt)

    pos = positions[step]

    # Drone position as a point
    rr.log("/world/drone", rr.Points3D(
        [pos],
        radii=0.1,
        colors=[[100, 180, 255]],
    ))

    # Trail: last N positions as a line strip
    trail_start = max(0, step - 200)
    rr.log("/world/drone/trail", rr.LineStrips3D(
        [positions[trail_start:step+1]],
        colors=[[100, 180, 255, 120]],
    ))

    # Metrics
    cumulative_reward += float(rewards_np[step])
    rr.log("/metrics/reward_step",      rr.Scalars(float(rewards_np[step])))
    rr.log("/metrics/reward_cumulative", rr.Scalars(cumulative_reward))
    rr.log("/metrics/altitude",         rr.Scalars(float(pos[2])))

    # Motor commands
    for m in range(actions_np.shape[1]):
        rr.log(f"/actions/motor_{m}", rr.Scalars(float(actions_np[step, m])))

print(f"Logged {len(positions)} steps to Rerun.")
print(f"Gates passed: {gates_passed}/{len(gate_pos_np)}")