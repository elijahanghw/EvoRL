import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as mpatches

from evorl.evo.genome import Genome
from real_quad_env_jax import QuadcopterRacingEnv, GATE_POS, GATE_YAW

env = QuadcopterRacingEnv(
    max_step=1000,
    dt=0.01,
    gates_ahead=1,
    motor_limit=1.0,
    initialize_at_random_gate=False,   # always start at gate 0 for fair comparison
    randomization=0.0,                 # no randomization during test
    vel_observations=True
)

genome, params = Genome.load(
    "./logs/quad_cmaes/best_genome_gen2301.npy",
    input_dim=env.obs_dim,
    output_dim=env.act_dim,
    hidden_dims=(64, 64),
)

# --------------------------------------------------------------------------- #
# JIT-compiled rollout (same scan pattern as the training pipeline)           #
# --------------------------------------------------------------------------- #
@jax.jit
def rollout(genome_params, key):
    obs, env_state = env.env_reset(key)

    def step_fn(carry, _):
        obs, env_state, cumulative_reward, done, key = carry
        key, subkey = jax.random.split(key)

        action = genome.forward(genome_params, obs)
        next_obs, next_env_state, reward, step_done, _ = env.env_step(
            subkey, env_state, action
        )

        reward = jnp.where(done, 0.0, reward)
        cumulative_reward = cumulative_reward + reward
        done = done | step_done

        # Carry world_state so we can plot xyz positions after the scan
        world_state = env_state["world_state"]
        return (next_obs, next_env_state, cumulative_reward, done, key), world_state

    init_carry = (obs, env_state, jnp.float32(0.0), jnp.bool_(False), key)
    (_, final_env_state, total_reward, _, _), world_states = jax.lax.scan(
        step_fn, init_carry, None, length=env.max_steps
    )
    # world_states: (max_steps, 16)  — positions are indices 0:3
    return total_reward, world_states, final_env_state


key = jax.random.PRNGKey(0)
print("Compiling rollout...")
total_reward, world_states, final_env_state = rollout(params, key)
total_reward.block_until_ready()   # wait for JIT compile + first run
print(f"Compile done. Re-running for timing...")

import time
t0 = time.perf_counter()
total_reward, world_states, final_env_state = rollout(params, key)
total_reward.block_until_ready()
print(f"Rollout took {(time.perf_counter()-t0)*1000:.1f} ms")

positions          = np.array(world_states[:, 0:3])          # (max_steps, 3)
gates_passed_total = int(final_env_state["num_gates_passed"])
print(f"Total reward: {float(total_reward):.3f},  gates passed: {gates_passed_total}")

# --------------------------------------------------------------------------- #
# Gate geometry helpers                                                        #
# --------------------------------------------------------------------------- #
GATE_HALF = 0.75   # half of the 1.5 m inner gate size

gate_pos_np = np.array(GATE_POS)
gate_yaw_np = np.array(GATE_YAW)
num_gates   = len(gate_pos_np)


def gate_corners_3d(pos, yaw):
    """4 corners of a vertical gate square for 3-D plotting."""
    right = np.array([-np.sin(yaw),  np.cos(yaw), 0.0])
    up    = np.array([ 0.0,          0.0,          1.0])
    c     = np.array(pos)
    return np.array([
        c + GATE_HALF * right + GATE_HALF * up,
        c - GATE_HALF * right + GATE_HALF * up,
        c - GATE_HALF * right - GATE_HALF * up,
        c + GATE_HALF * right - GATE_HALF * up,
    ])


# --------------------------------------------------------------------------- #
# Figure 1 — 3-D trajectory                                                   #
# --------------------------------------------------------------------------- #
fig = plt.figure(figsize=(12, 8))
ax  = fig.add_subplot(111, projection="3d")

x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
t_norm  = np.linspace(0, 1, len(x))

# Colour trajectory by time (cool colormap: purple=start, cyan=end)
for i in range(len(x) - 1):
    ax.plot(x[i:i+2], y[i:i+2], z[i:i+2], color=plt.cm.cool(t_norm[i]), lw=1.5)

ax.scatter(*positions[0],  s=80, color="green", zorder=10, label="Start")
ax.scatter(*positions[-1], s=80, color="red",   zorder=10, label="End")

# Draw gates as shaded squares
for i in range(num_gates):
    corners = gate_corners_3d(gate_pos_np[i], float(gate_yaw_np[i]))
    poly    = Poly3DCollection([corners], alpha=0.25, facecolor="orange",
                               edgecolor="darkorange", linewidth=1.5)
    ax.add_collection3d(poly)
    ax.text(gate_pos_np[i, 0], gate_pos_np[i, 1],
            gate_pos_np[i, 2] + GATE_HALF + 0.15,
            str(i), ha="center", va="bottom", fontsize=9, color="darkorange",
            fontweight="bold")

# Arrows showing lap direction between gates
for i in range(num_gates):
    g0  = gate_pos_np[i]
    g1  = gate_pos_np[(i + 1) % num_gates]
    mid = (g0 + g1) / 2
    d   = g1 - g0
    ax.quiver(mid[0], mid[1], mid[2], d[0], d[1], d[2],
              length=0.35, normalize=True, color="grey",
              alpha=0.6, arrow_length_ratio=0.4)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)  [down = positive]")
ax.set_title(
    f"CMA-ES Quadcopter Trajectory  —  Gates passed: {gates_passed_total}/{num_gates}"
)
ax.legend(handles=[
    mpatches.Patch(color="royalblue", label="Trajectory (purple=start, cyan=end)"),
    mpatches.Patch(color="green",     label="Start"),
    mpatches.Patch(color="red",       label="End"),
    mpatches.Patch(color="orange", alpha=0.5, label="Gates"),
])

# Equal aspect ratio
max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2
mx, my, mz = (x.max()+x.min())/2, (y.max()+y.min())/2, (z.max()+z.min())/2
ax.set_xlim(mx - max_range, mx + max_range)
ax.set_ylim(my - max_range, my + max_range)
ax.set_zlim(mz - max_range, mz + max_range)

plt.tight_layout()
plt.savefig("trajectory_3d.png", dpi=150)
print("Saved trajectory_3d.png")

# --------------------------------------------------------------------------- #
# Figure 2 — top-down (XY) view                                               #
# --------------------------------------------------------------------------- #
fig2, ax2 = plt.subplots(figsize=(7, 7))

for i in range(len(x) - 1):
    ax2.plot(x[i:i+2], y[i:i+2], color=plt.cm.cool(t_norm[i]), lw=1.5)

ax2.scatter(x[0],  y[0],  s=80, color="green", zorder=5, label="Start")
ax2.scatter(x[-1], y[-1], s=80, color="red",   zorder=5, label="End")

for i in range(num_gates):
    g  = gate_pos_np[i]
    yw = float(gate_yaw_np[i])
    # Gate appears as a line segment in top-down view (width only, no height)
    right_xy = np.array([-np.sin(yw), np.cos(yw)]) * GATE_HALF
    ax2.plot([g[0] - right_xy[0], g[0] + right_xy[0]],
             [g[1] - right_xy[1], g[1] + right_xy[1]],
             color="darkorange", lw=3, zorder=4)
    ax2.text(g[0], g[1] + 0.2, str(i),
             ha="center", fontsize=9, color="darkorange", fontweight="bold")

ax2.set_xlabel("X (m)")
ax2.set_ylabel("Y (m)")
ax2.set_title(f"Top-down view  —  Gates passed: {gates_passed_total}/{num_gates}")
ax2.set_aspect("equal")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("trajectory_topdown.png", dpi=150)
print("Saved trajectory_topdown.png")

plt.show()