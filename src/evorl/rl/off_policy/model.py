import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence

# class Actor(nn.Module):
#     hidden_dims: Sequence[int]
#     output_dim:  int
        
#     @nn.compact
#     def __call__(self, x):
#         for h in self.hidden_dims:
#             # x = nn.Dense(h)(x)
#             x = nn.Dense(h, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
#             x = nn.relu(x)
#         return nn.tanh(nn.Dense(self.output_dim)(x))

# class Critic(nn.Module):
#     hidden_dims: Sequence[int]
 
#     @nn.compact
#     def __call__(self, x):
#         for h in self.hidden_dims:
#             # x = nn.Dense(h)(x)
#             x = nn.Dense(h, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
#             x = nn.relu(x)
#         return nn.Dense(1)(x)
    

def uniform_symmetric(scale):
    def init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, minval=-scale, maxval=scale)
    return init

def kaiming_uniform():
    def init(key, shape, dtype=jnp.float32):
        fan_in = shape[0]
        limit = jnp.sqrt(1.0 / fan_in)
        return jax.random.uniform(key, shape, dtype, minval=-limit, maxval=limit)
    return init

init_w = 3e-3

class Actor(nn.Module):
    hidden_dims: Sequence[int]
    output_dim:  int

    @nn.compact
    def __call__(self, x):
        for h in self.hidden_dims:
            x = nn.Dense(h, kernel_init=kaiming_uniform(), bias_init=kaiming_uniform())(x)
            x = nn.relu(x)
        return nn.tanh(nn.Dense(self.output_dim,
                                kernel_init=uniform_symmetric(init_w),
                                bias_init=uniform_symmetric(init_w))(x))
    
class SACActor(nn.Module):
    hidden_dims: Sequence[int]
    output_dim:  int

    @nn.compact
    def __call__(self, key, x):
        for h in self.hidden_dims:
            x = nn.Dense(h, kernel_init=kaiming_uniform(), bias_init=kaiming_uniform())(x)
            x = nn.relu(x)
        output = nn.Dense(2*self.output_dim, kernel_init=uniform_symmetric(init_w), bias_init=uniform_symmetric(init_w))(x)
        mean, log_std = jnp.split(output, 2, axis= -1)
        log_std = jnp.clip(log_std, -20, 2)
        std = jnp.exp(log_std)

        raw = mean + std * jax.random.normal(key, mean.shape)

        log_prob = -0.5 * jnp.sum(
            jnp.log(2 * jnp.pi) + 2 * log_std + ((raw - mean) / std) ** 2,
            axis=-1, keepdims=True
        )

        action = jnp.tanh(raw)

        log_prob = log_prob - jnp.sum(jnp.log(1 - action**2 + 1e-6), axis=-1, keepdims=True)

        return action, log_prob

class Critic(nn.Module):
    hidden_dims: Sequence[int]

    @nn.compact
    def __call__(self, x):
        for h in self.hidden_dims:
            x = nn.Dense(h, kernel_init=kaiming_uniform(), bias_init=kaiming_uniform())(x)
            x = nn.relu(x)
        return nn.Dense(1,
                        kernel_init=uniform_symmetric(init_w),
                        bias_init=uniform_symmetric(init_w))(x)