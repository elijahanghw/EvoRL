import jax
import jax.numpy as jnp

# Physical constants
G = 9.81

# Motor speed range (rad/s)
W_MIN_N = 0.0
W_MAX_N = 5000.0

# Gate configuration for race track
GATE_RADIUS = 1.5
GATE_POS = jnp.array([
    [ GATE_RADIUS,  -GATE_RADIUS, -1.5],
    [ 0,             0,           -1.5],
    [-GATE_RADIUS,   GATE_RADIUS, -1.5],
    [ 0,           2*GATE_RADIUS, -1.5],
    [ GATE_RADIUS,   GATE_RADIUS, -1.5],
    [ 0,             0,           -1.5],
    [-GATE_RADIUS,  -GATE_RADIUS, -1.5],
    [ 0,          -2*GATE_RADIUS, -1.5]
], dtype=jnp.float32)

GATE_YAW = jnp.array([1, 2, 1, 0, -1, -2, -1, 0], dtype=jnp.float32) * jnp.pi / 2
START_POS = GATE_POS[0] + jnp.array([0, -1.0, 0], dtype=jnp.float32)

# Propeller axes (all pointing down)
AXES = jnp.array([
    [0, 0, -1],
    [0, 0, -1],
    [0, 0, -1],
    [0, 0, -1]
], dtype=jnp.float32)

# Default quadcopter parameters (can be randomized)
DEFAULT_PARAMS = jnp.array([
    5.07e-07,    # k_wz
    0.0,         # k_z
    0.0,         # k_wx
    -6.51e-05,   # k_x
    0.0,         # k_wy
    -6.32e-05,   # k_y
    # k_p1, k_p2, k_p3, k_p4 (roll moments)
    -1.62e-05, -1.63e-05, 1.60e-05, 1.58e-05,
    # k_pd1, k_pd2, k_pd3, k_pd4 (roll moment derivatives)
    0.0, 0.0, 0.0, 0.0,
    # k_q1, k_q2, k_q3, k_q4 (pitch moments)
    -8.10e-06, 1.07e-05, -9.93e-06, 9.14e-06,
    # k_qd1, k_qd2, k_qd3, k_qd4 (pitch moment derivatives)
    0.0, 0.0, 0.0, 0.0,
    # k_r1, k_r2, k_r3, k_r4 (yaw moments)
    -3.08e-06, 2.01e-06, 3.19e-06, -2.32e-06,
    # k_rd1, k_rd2, k_rd3, k_rd4 (yaw moment derivatives)
    -1.37e-03, 1.37e-03, 1.37e-03, -1.37e-03,
    0.04,     # tau (motor time constant)
    0.8,      # k (motor response curve parameter)
    497.53,    # w_min (minimum motor speed)
    5200.73,   # w_max (maximum motor speed)
], dtype=jnp.float32)


# ============================================================================
# DYNAMICS FUNCTIONS
# ============================================================================

def rotation_matrix(phi, theta, psi):
    """Compute rotation matrix from body to world frame."""
    # Roll
    Rx = jnp.array([
        [1, 0, 0],
        [0, jnp.cos(phi), -jnp.sin(phi)],
        [0, jnp.sin(phi), jnp.cos(phi)]
    ])
    # Pitch
    Ry = jnp.array([
        [jnp.cos(theta), 0, jnp.sin(theta)],
        [0, 1, 0],
        [-jnp.sin(theta), 0, jnp.cos(theta)]
    ])
    # Yaw
    Rz = jnp.array([
        [jnp.cos(psi), -jnp.sin(psi), 0],
        [jnp.sin(psi), jnp.cos(psi), 0],
        [0, 0, 1]
    ])
    return Rz @ Ry @ Rx


def quadcopter_dynamics(state, action, params):
    # Unpack state
    x, y, z = state[0], state[1], state[2]
    vx, vy, vz = state[3], state[4], state[5]
    phi, theta, psi = state[6], state[7], state[8]
    p, q, r = state[9], state[10], state[11]
    w1, w2, w3, w4 = state[12], state[13], state[14], state[15]
    
    # Unpack actions (normalized motor commands)
    u1, u2, u3, u4 = action[0], action[1], action[2], action[3]
    
    # Unpack parameters
    k_wz, k_z, k_wx, k_x, k_wy, k_y = params[0:6]
    k_p1, k_p2, k_p3, k_p4 = params[6:10]
    k_pd1, k_pd2, k_pd3, k_pd4 = params[10:14]
    k_q1, k_q2, k_q3, k_q4 = params[14:18]
    k_qd1, k_qd2, k_qd3, k_qd4 = params[18:22]
    k_r1, k_r2, k_r3, k_r4 = params[22:26]
    k_rd1, k_rd2, k_rd3, k_rd4 = params[26:30]
    tau, k, w_min, w_max = params[30], params[31], params[32], params[33]
    
    # Convert normalized motor speeds to rad/s
    W1 = (w1 + 1) / 2 * (W_MAX_N - W_MIN_N) + W_MIN_N
    W2 = (w2 + 1) / 2 * (W_MAX_N - W_MIN_N) + W_MIN_N
    W3 = (w3 + 1) / 2 * (W_MAX_N - W_MIN_N) + W_MIN_N
    W4 = (w4 + 1) / 2 * (W_MAX_N - W_MIN_N) + W_MIN_N
    
    # Convert motor commands to [0, 1]
    U1 = (u1 + 1) / 2
    U2 = (u2 + 1) / 2
    U3 = (u3 + 1) / 2
    U4 = (u4 + 1) / 2
    
    # Steady-state motor response
    Wc1 = (w_max - w_min) * jnp.sqrt(k * U1**2 + (1 - k) * U1) + w_min
    Wc2 = (w_max - w_min) * jnp.sqrt(k * U2**2 + (1 - k) * U2) + w_min
    Wc3 = (w_max - w_min) * jnp.sqrt(k * U3**2 + (1 - k) * U3) + w_min
    Wc4 = (w_max - w_min) * jnp.sqrt(k * U4**2 + (1 - k) * U4) + w_min
    
    # Motor dynamics (first-order)
    d_W1 = (Wc1 - W1) / tau
    d_W2 = (Wc2 - W2) / tau
    d_W3 = (Wc3 - W3) / tau
    d_W4 = (Wc4 - W4) / tau
    
    # Normalized motor speed derivatives
    d_w1 = d_W1 / (W_MAX_N - W_MIN_N) * 2
    d_w2 = d_W2 / (W_MAX_N - W_MIN_N) * 2
    d_w3 = d_W3 / (W_MAX_N - W_MIN_N) * 2
    d_w4 = d_W4 / (W_MAX_N - W_MIN_N) * 2
    
    # Rotation matrix
    R = rotation_matrix(phi, theta, psi)
    
    # Body velocity
    vel_world = jnp.array([vx, vy, vz])
    vel_body = R.T @ vel_world
    vbx, vby, vbz = vel_body[0], vel_body[1], vel_body[2]
    vb = vel_body
    
    # Compute velocity projections for drag (perpendicular and parallel components)
    # vp = velocity perpendicular to propeller axis
    # vd = velocity along propeller axis (dot product)
    vp0 = vb - jnp.dot(AXES[0, :], vb) * AXES[0, :, jnp.newaxis]
    vp1 = vb - jnp.dot(AXES[1, :], vb) * AXES[1, :, jnp.newaxis]
    vp2 = vb - jnp.dot(AXES[2, :], vb) * AXES[2, :, jnp.newaxis]
    vp3 = vb - jnp.dot(AXES[3, :], vb) * AXES[3, :, jnp.newaxis]

    vd0 = AXES[0, 0] * vbx + AXES[0, 1] * vby + AXES[0, 2] * vbz
    vd1 = AXES[1, 0] * vbx + AXES[1, 1] * vby + AXES[1, 2] * vbz
    vd2 = AXES[2, 0] * vbx + AXES[2, 1] * vby + AXES[2, 2] * vbz
    vd3 = AXES[3, 0] * vbx + AXES[3, 1] * vby + AXES[3, 2] * vbz
    
    # Thrust and drag forces
    inflow_coeff = 2 * jnp.pi / 0.127
    
    fx = (AXES[0, 0] * W1**2 + AXES[1, 0] * W2**2 + AXES[2, 0] * W3**2 + AXES[3, 0] * W4**2 
          - inflow_coeff * (vd0 * AXES[0, 0] * W1 + vd1 * AXES[1, 0] * W2 + 
                          vd2 * AXES[2, 0] * W3 + vd3 * AXES[3, 0] * W4))
    
    fy = (AXES[0, 1] * W1**2 + AXES[1, 1] * W2**2 + AXES[2, 1] * W3**2 + AXES[3, 1] * W4**2 
          - inflow_coeff * (vd0 * AXES[0, 1] * W1 + vd1 * AXES[1, 1] * W2 + 
                          vd2 * AXES[2, 1] * W3 + vd3 * AXES[3, 1] * W4))
    
    fz = (AXES[0, 2] * W1**2 + AXES[1, 2] * W2**2 + AXES[2, 2] * W3**2 + AXES[3, 2] * W4**2 
          - inflow_coeff * (vd0 * AXES[0, 2] * W1 + vd1 * AXES[1, 2] * W2 + 
                          vd2 * AXES[2, 2] * W3 + vd3 * AXES[3, 2] * W4))
    
    # Drag from perpendicular velocity components
    dx = vp0[0, 0] * W1 + vp1[0, 0] * W2 + vp2[0, 0] * W3 + vp3[0, 0] * W4
    dy = vp0[1, 0] * W1 + vp1[1, 0] * W2 + vp2[1, 0] * W3 + vp3[1, 0] * W4
    dz = vp0[2, 0] * W1 + vp1[2, 0] * W2 + vp2[2, 0] * W3 + vp3[2, 0] * W4

    # Simplified drag calculation
    Fx = k_wx*fx + k_x*dx
    Fy = k_wy*fy + k_y*dy
    Fz = k_wz*fz + k_z*dz
    
    # Moments
    Mx = (k_p1 * W1**2 + k_p2 * W2**2 + k_p3 * W3**2 + k_p4 * W4**2 +
          k_pd1 * d_W1 + k_pd2 * d_W2 + k_pd3 * d_W3 + k_pd4 * d_W4)
    My = (k_q1 * W1**2 + k_q2 * W2**2 + k_q3 * W3**2 + k_q4 * W4**2 +
          k_qd1 * d_W1 + k_qd2 * d_W2 + k_qd3 * d_W3 + k_qd4 * d_W4)
    Mz = (k_r1 * W1**2 + k_r2 * W2**2 + k_r3 * W3**2 + k_r4 * W4**2 +
          k_rd1 * d_W1 + k_rd2 * d_W2 + k_rd3 * d_W3 + k_rd4 * d_W4)
    
    # Position derivatives
    d_x = vx
    d_y = vy
    d_z = vz
    
    # Velocity derivatives (acceleration in world frame)
    forces_body = jnp.array([Fx, Fy, Fz])
    forces_world = R @ forces_body
    d_vx = forces_world[0]
    d_vy = forces_world[1]
    d_vz = G + forces_world[2]
    
    # Attitude derivatives (Euler angle rates)
    d_phi = p + q * jnp.sin(phi) * jnp.tan(theta) + r * jnp.cos(phi) * jnp.tan(theta)
    d_theta = q * jnp.cos(phi) - r * jnp.sin(phi)
    # Prevent division by zero with safe cos
    cos_theta = jnp.cos(theta)
    cos_theta_safe = jnp.where(jnp.abs(cos_theta) < 0.01, 0.01 * jnp.sign(cos_theta), cos_theta)
    d_psi = q * jnp.sin(phi) / cos_theta_safe + r * jnp.cos(phi) / cos_theta_safe
    
    # Angular rate derivatives
    d_p = Mx
    d_q = My
    d_r = Mz
    
    # Return state derivatives
    return jnp.array([
        d_x, d_y, d_z, d_vx, d_vy, d_vz, 
        d_phi, d_theta, d_psi, d_p, d_q, d_r,
        d_w1, d_w2, d_w3, d_w4
    ])

class QuadcopterRacingEnv():
    
    def __init__(
        self,
        max_steps=1200,
        dt=0.01,
        gates_ahead=1,
        motor_limit=1.0,
        initialize_at_random_gate=True,
        randomization=0.3,
        vel_observations=True,
        gate_pos=GATE_POS,
        gate_yaw=GATE_YAW,
        start_pos=START_POS,
        **kwargs
    ):
        
        self.max_steps = max_steps
        self.dt = dt
        self.gates_ahead = gates_ahead
        self.motor_limit = motor_limit
        self.initialize_at_random_gate = initialize_at_random_gate
        self.randomization = randomization
        self.vel_observations = vel_observations
        
        # Race track configuration
        self.gate_pos = gate_pos
        self.gate_yaw = gate_yaw
        self.start_pos = start_pos
        self.num_gates = len(gate_pos)
        
        # Compute relative gate positions
        self.gate_pos_rel, self.gate_yaw_rel = self._compute_relative_gates()
        
        # Define observation and action space dimensions
        if self.vel_observations:
            # Obs: pos[3] + vel[3] + att[3] + rates[3] + rpms[4] + future_gates[4*gates_ahead]
            self.obs_dim = 16 + 4 * gates_ahead
        else:
            # Obs: pos[3] + att[3] + rates[3] + rpms[4] + future_gates[4*gates_ahead]
            self.obs_dim = 13 + 4 * gates_ahead
        
        # Action: 4 motor commands
        self.act_dim = 4
        
        # Parameters
        self.params = DEFAULT_PARAMS
    
    def _compute_relative_gates(self):
        """Compute relative positions and orientations of gates."""
        gate_pos_rel = jnp.zeros((self.num_gates, 3), dtype=jnp.float32)
        gate_yaw_rel = jnp.zeros(self.num_gates, dtype=jnp.float32)
        
        rel_pos_list = []
        rel_yaw_list = []
        
        for i in range(self.num_gates):
            prev_i = (i - 1) % self.num_gates
            
            # Relative position
            rel_pos = self.gate_pos[i] - self.gate_pos[prev_i]
            
            # Rotate to previous gate frame
            yaw_prev = self.gate_yaw[prev_i]
            cos_yaw = jnp.cos(yaw_prev)
            sin_yaw = jnp.sin(yaw_prev)
            R = jnp.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]])
            rel_pos_xy = R @ rel_pos[0:2]
            rel_pos = jnp.array([rel_pos_xy[0], rel_pos_xy[1], rel_pos[2]])
            
            # Relative yaw
            rel_yaw = self.gate_yaw[i] - yaw_prev
            # Wrap to [-pi, pi]
            rel_yaw = jnp.remainder(rel_yaw + jnp.pi, 2 * jnp.pi) - jnp.pi
            
            rel_pos_list.append(rel_pos)
            rel_yaw_list.append(rel_yaw)
        
        return jnp.array(rel_pos_list), jnp.array(rel_yaw_list)
    
    def _randomize_params(self, randkey):
        """
        Randomize quadcopter parameters by ±30% around default values.
        Similar to: randomization_mini_30_percent
        
        Special handling for k (index 31): capped at 1.0 for upper bound
        """
        rand_max = 1 + self.randomization
        rand_min = 1 - self.randomization
        
        # Generate random multipliers between 0.8 and 1.2 for each parameter
        multipliers = jax.random.uniform(randkey, shape=DEFAULT_PARAMS.shape, minval=rand_min, maxval=rand_max)
        
        # Special case for k (motor response curve parameter, index 31)
        # Upper bound should be min(value*1.2, 1.0)
        k_index = 31
        k_value = DEFAULT_PARAMS[k_index]
        k_upper = jnp.minimum(k_value * rand_max, 1.0)
        k_multiplier = jax.random.uniform(randkey, shape=(), minval=rand_min, maxval=k_upper/k_value)
        
        # Apply the special multiplier for k
        multipliers = multipliers.at[k_index].set(k_multiplier)
        
        # Randomize parameters
        randomized_params = DEFAULT_PARAMS * multipliers
        
        return randomized_params
    
    def env_reset(self, randkey):
        """Reset environment to initial state."""
        key1, key2, key3, key4 = jax.random.split(randkey, 4)
        
        # Randomize parameters (if enabled)
        params = self._randomize_params(key4)
        
        # Determine starting gate
        if self.initialize_at_random_gate:
            target_gate = jax.random.randint(key1, (), 0, self.num_gates)
            gate_pos = self.gate_pos[target_gate]
            gate_yaw = self.gate_yaw[target_gate]
            # Start 1m in front of gate
            start_x = gate_pos[0] - jnp.cos(gate_yaw)
            start_y = gate_pos[1] - jnp.sin(gate_yaw)
            start_z = gate_pos[2]
        else:
            target_gate = 0
            start_x = self.start_pos[0]
            start_y = self.start_pos[1]
            start_z = self.start_pos[2]
        
        # Randomize initial state
        pos = jax.random.uniform(key2, (3,), minval=jnp.array([start_x - 0.3, start_y - 0.3, start_z - 0.3]),
                                                maxval=jnp.array([start_x + 0.3, start_y + 0.3, start_z + 0.3]))
        vel = jax.random.uniform(key2, (3,), minval=-0.5, maxval=0.5)
        att = jax.random.uniform(key2, (3,), minval=jnp.array([-jnp.pi/9, -jnp.pi/9, -jnp.pi]),
                                                maxval=jnp.array([jnp.pi/9, jnp.pi/9, jnp.pi]))
        rates = jax.random.uniform(key3, (3,), minval=-0.1, maxval=0.1)
        rpms = jax.random.uniform(key3, (4,), minval=-1.0, maxval=1.0)

        # Construct world state: [x, y, z, vx, vy, vz, phi, theta, psi, p, q, r, w1, w2, w3, w4]
        world_state = jnp.concatenate([pos, vel, att, rates, rpms])
        
        # Environment state includes world state and tracking info
        env_state = {
            'world_state': world_state,
            'target_gate': target_gate,
            'num_gates_passed': jnp.int32(0),
            'step_count': jnp.int32(0),
            'prev_action': jnp.zeros(4, dtype=jnp.float32),
            'params': params,  # Store randomized parameters
        }
        
        # Get observation
        obs = self._get_observation(env_state)
        
        return obs, env_state
    
    def env_step(self, randkey, env_state, action):
        """Take one step in the environment."""
        # Clip actions to motor limits
        action = jnp.clip(action, -1.0, 2.0 * self.motor_limit - 1.0)
        
        # Get current state and parameters
        world_state = env_state['world_state']
        target_gate = env_state['target_gate']
        params = env_state['params']  # Use episode-specific parameters
        step_count = env_state['step_count']
        prev_action = env_state['prev_action']
        num_gates_passed = env_state['num_gates_passed']
        
        # Compute dynamics using episode-specific parameters
        state_dot = quadcopter_dynamics(world_state, action, params)
        
        # Euler integration
        new_world_state = world_state + self.dt * state_dot
        
        # Extract positions for reward/termination
        pos_old = world_state[0:3]
        pos_new = new_world_state[0:3]
        
        # Get target gate info
        gate_pos = self.gate_pos[target_gate % self.num_gates]
        gate_yaw = self.gate_yaw[target_gate % self.num_gates]
        
        # Check gate passing - Multi-tier system (3m, 2m, 1.5m)
        normal = jnp.array([jnp.cos(gate_yaw), jnp.sin(gate_yaw)])
        pos_old_proj = (pos_old[0] - gate_pos[0]) * normal[0] + (pos_old[1] - gate_pos[1]) * normal[1]
        pos_new_proj = (pos_new[0] - gate_pos[0]) * normal[0] + (pos_new[1] - gate_pos[1]) * normal[1]
        
        passed_gate_plane = (pos_old_proj < 0) & (pos_new_proj > 0)
        
        # Check passing through each gate tier (all centered at gate_pos)
        gate_size_large = 2.0   # Outer gate (easiest)
        gate_size_medium = 1.75  # Middle gate
        gate_size_small = 1.5   # Inner gate (hardest)
        
        # Check if passed through each tier
        passed_large = passed_gate_plane & (jnp.abs(pos_new - gate_pos) < gate_size_large / 2).all()
        passed_medium = passed_gate_plane & (jnp.abs(pos_new - gate_pos) < gate_size_medium / 2).all()
        passed_small = passed_gate_plane & (jnp.abs(pos_new - gate_pos) < gate_size_small / 2).all()
        
        # Determine which tier was passed (highest precision)
        gate_passed = passed_small
        
        # Collision
        gate_collision = passed_gate_plane & (jnp.abs(pos_new - gate_pos) > gate_size_small / 2).any()
        
        # Check collisions and bounds
        ground_collision = new_world_state[2] > 0  # z > 0 (z points down)
        out_of_bounds = ((jnp.abs(new_world_state[0:2]) > 5).any() |
                        (new_world_state[2] < -7) |
                        (jnp.abs(new_world_state[9:12]) > 1000).any())
        
        # Compute reward - DENSE REWARD SHAPING for better EA learning
        # 1. Progress reward: continuous feedback every step (like RL's TD error)
        d2g_old = jnp.linalg.norm(pos_old - gate_pos)
        d2g_new = jnp.linalg.norm(pos_new - gate_pos)
        progress_reward = (d2g_old - d2g_new) * 1.0
        
        # 2. Survival reward: staying alive is good
        survival_reward = self.dt
        
        # Combine base rewards
        reward = progress_reward # + survival_reward
        
        # 3. Gate passing: tiered rewards based on precision
        # +15 for smallest gate (1.5m), +10 for medium (2m), +5 for large (3m)
        # gate_reward = jnp.where(passed_small, 15.0,
        #                jnp.where(passed_medium, 10.0,
        #                 jnp.where(passed_large, 5.0, 0.0)))
        gate_reward = jnp.where(passed_small, 10.0, 0.0)
        reward = reward + gate_reward
        
        # 4. Collision penalty: large negative (terminal state penalty)
        # reward = jnp.where(ground_collision | out_of_bounds | gate_collision, -10.0, reward)
        reward = jnp.where(ground_collision | out_of_bounds, -10.0, reward)
        
        # Update target gate if passed
        new_target_gate = jnp.where(gate_passed, (target_gate + 1) % self.num_gates, target_gate)
        new_num_gates_passed = jnp.where(gate_passed, num_gates_passed + 1, num_gates_passed)
        
        # Check termination
        max_steps_reached = step_count >= self.max_steps
        done = max_steps_reached | ground_collision | out_of_bounds | gate_collision
        
        # Update environment state
        new_env_state = {
            'world_state': new_world_state,
            'target_gate': new_target_gate,
            'num_gates_passed': new_num_gates_passed,
            'step_count': step_count + 1,
            'prev_action': action,
            'params': params,  # Preserve episode-specific parameters
        }
        
        # Get new observation
        obs = self._get_observation(new_env_state)
        
        return obs, new_env_state, reward, done, {}
    
    def _get_observation(self, env_state):
        """
        Extract observation from environment state.
        
        Observation is in the target gate's reference frame.
        """
        world_state = env_state['world_state']
        target_gate = env_state['target_gate']
        
        # Get target gate info
        gate_pos = self.gate_pos[target_gate % self.num_gates]
        gate_yaw = self.gate_yaw[target_gate % self.num_gates]
        
        # Position and velocity in gate frame
        pos_world = world_state[0:3]
        vel_world = world_state[3:6]
        
        # Rotation matrix from world to gate frame
        cos_yaw = jnp.cos(gate_yaw)
        sin_yaw = jnp.sin(gate_yaw)
        R_2d = jnp.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]])
        
        # Transform position
        pos_gate_xy = R_2d @ (pos_world[0:2] - gate_pos[0:2])
        pos_gate = jnp.array([pos_gate_xy[0], pos_gate_xy[1], pos_world[2] - gate_pos[2]])
        
        # Transform velocity
        vel_gate_xy = R_2d @ vel_world[0:2]
        vel_gate = jnp.array([vel_gate_xy[0], vel_gate_xy[1], vel_world[2]])
        
        # Attitude (relative yaw)
        att = world_state[6:9]
        yaw_rel = att[2] - gate_yaw
        yaw_rel = jnp.remainder(yaw_rel + jnp.pi, 2 * jnp.pi) - jnp.pi
        att_gate = jnp.array([att[0], att[1], yaw_rel])
        
        # Rates and RPMs
        rates = world_state[9:12]
        rpms = world_state[12:16]
        
        # Build base observation
        if self.vel_observations:
            obs = jnp.concatenate([pos_gate, vel_gate, att_gate, rates, rpms])
        else:
            # obs = jnp.concatenate([pos_gate, vel_gate, att_gate, rpms])
            obs = jnp.concatenate([pos_gate, att_gate, rates, rpms])

        # Add future gates
        future_gates_info = []
        for i in range(self.gates_ahead):
            next_gate_idx = (target_gate + i + 1) % self.num_gates
            rel_pos = self.gate_pos_rel[next_gate_idx]
            rel_yaw = self.gate_yaw_rel[next_gate_idx]
            future_gates_info.append(jnp.concatenate([rel_pos, rel_yaw[None]]))
        
        if future_gates_info:
            obs = jnp.concatenate([obs] + future_gates_info)
        
        return obs
    
    # @property
    # def input_shape(self):
    #     return self._input_shape
    
    # @property
    # def output_shape(self):
    #     return self._output_shape
    
    def show(self, state, randkey, act_func, params, *args, **kwargs):
        """Optional: implement visualization."""
        raise NotImplementedError("Visualization not implemented")

