import numpy as np
import jax.numpy as jnp
import jax
from typing import NamedTuple


class BufferState(NamedTuple):
    states:      jnp.ndarray   # (max_size, state_dim)
    actions:     jnp.ndarray   # (max_size, action_dim)
    rewards:     jnp.ndarray   # (max_size,)
    next_states: jnp.ndarray   # (max_size, state_dim)
    terminals:   jnp.ndarray   # (max_size,)
    pos:         jnp.ndarray   # scalar int32
    size:        jnp.ndarray   # scalar int32


class ReplayBuffer:
    """Fully on-device JAX replay buffer, zero host-device transfers during training."""

    def __init__(self, state_dim: int, action_dim: int, max_size: int = 1_000_000):
        self.max_size   = int(max_size)
        self.state_dim  = state_dim
        self.action_dim = action_dim

    def init(self) -> BufferState:
        return BufferState(
            states      = jnp.zeros((self.max_size, self.state_dim),  dtype=jnp.float32),
            actions     = jnp.zeros((self.max_size, self.action_dim), dtype=jnp.float32),
            rewards     = jnp.zeros((self.max_size,),                 dtype=jnp.float32),
            next_states = jnp.zeros((self.max_size, self.state_dim),  dtype=jnp.float32),
            terminals   = jnp.zeros((self.max_size,),                 dtype=jnp.float32),
            pos         = jnp.int32(0),
            size        = jnp.int32(0),
        )

    @staticmethod
    def add_batch(buf: BufferState,
                  states:      jnp.ndarray,
                  actions:     jnp.ndarray,
                  rewards:     jnp.ndarray,
                  next_states: jnp.ndarray,
                  terminals:   jnp.ndarray) -> BufferState:
        """Insert a batch of B transitions into the circular buffer (fully on-device)."""
        B        = states.shape[0]
        max_size = buf.states.shape[0]
        indices  = (jnp.arange(B, dtype=jnp.int32) + buf.pos) % max_size

        new_states      = buf.states.at[indices].set(states)
        new_actions     = buf.actions.at[indices].set(actions)
        new_rewards     = buf.rewards.at[indices].set(rewards.reshape(-1))
        new_next_states = buf.next_states.at[indices].set(next_states)
        new_terminals   = buf.terminals.at[indices].set(terminals.reshape(-1).astype(jnp.float32))
        new_pos         = (buf.pos + B) % max_size
        new_size        = jnp.minimum(buf.size + B, max_size)

        return BufferState(
            states      = new_states,
            actions     = new_actions,
            rewards     = new_rewards,
            next_states = new_next_states,
            terminals   = new_terminals,
            pos         = new_pos,
            size        = new_size,
        )

    @staticmethod
    def sample(buf: BufferState, batch_size: int, rng_key: jax.Array):
        """Sample a batch entirely on-device — no host transfer."""
        indices = jax.random.randint(rng_key, shape=(batch_size,),
                                     minval=0, maxval=buf.size)
        return (
            buf.states[indices],
            buf.actions[indices],
            buf.rewards[indices],
            buf.next_states[indices],
            buf.terminals[indices],
        )
