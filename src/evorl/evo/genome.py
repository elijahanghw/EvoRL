import jax
import jax.numpy as jnp
import numpy as np


class Genome:
    def __init__(self,
                 input_dim,
                 output_dim,
                 hidden_dims,
                 activation=jax.nn.relu,
                 output_transform=jax.nn.tanh):

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.output_transform = output_transform

        # Pre-compute weight/bias slice indices for fast decode
        self._layer_dims = [input_dim] + list(hidden_dims) + [output_dim]
        weight_sizes = [self._layer_dims[i] * self._layer_dims[i + 1]
                        for i in range(len(self._layer_dims) - 1)]
        bias_sizes = list(hidden_dims) + [output_dim]

        self.num_weights = sum(weight_sizes)
        self.num_biases = sum(bias_sizes)
        self.genome_length = self.num_weights + self.num_biases

        # Build slice boundaries so we can split the flat genome quickly
        w_cuts = [0]
        for s in weight_sizes:
            w_cuts.append(w_cuts[-1] + s)
        b_cuts = [self.num_weights]
        for s in bias_sizes:
            b_cuts.append(b_cuts[-1] + s)

        self._w_cuts = w_cuts   # pairs (w_cuts[i], w_cuts[i+1]) per layer
        self._b_cuts = b_cuts   # pairs (b_cuts[i], b_cuts[i+1]) per layer

        # JIT-compile forward once at construction time so every call into
        # lax.scan (inside evaluate_individual) hits a compiled kernel.
        self.forward = jax.jit(self._forward_impl)

    def decode(self, genome):
        layers = []
        n = len(self._layer_dims) - 1
        for i in range(n):
            in_d  = self._layer_dims[i]
            out_d = self._layer_dims[i + 1]
            W = genome[self._w_cuts[i]:self._w_cuts[i + 1]].reshape(out_d, in_d)
            b = genome[self._b_cuts[i]:self._b_cuts[i + 1]]
            layers.append((W, b))
        return layers

    def _forward_impl(self, genome, x):
        layers = self.decode(genome)
        h = x
        for i, (W, b) in enumerate(layers):
            h = W @ h + b
            if i < len(layers) - 1:
                h = self.activation(h)
            else:
                h = self.output_transform(h)
        return h

    # forward is set to jax.jit(_forward_impl) in __init__

    # ---------------------------------------------------------------------- #
    # Deployment helpers                                                       #
    # ---------------------------------------------------------------------- #

    @classmethod
    def load(cls, path: str,
             input_dim: int,
             output_dim: int,
             hidden_dims: tuple,
             activation=jax.nn.relu,
             output_transform=jax.nn.tanh):
        """
        Load a saved genome from a ``.npy`` file and return a ready-to-use
        ``(genome, genome_vector)`` pair.

        Parameters
        ----------
        path            : str  — path to the ``.npy`` file saved by CMAES.train
        input_dim       : int  — must match the architecture used during training
        output_dim      : int
        hidden_dims     : tuple[int, ...]
        activation      : callable  (default: jax.nn.relu)
        output_transform: callable  (default: jax.nn.tanh)

        Returns
        -------
        genome : Genome
            A fully constructed Genome instance (with JIT-compiled forward).
        genome_vector : jnp.ndarray, shape (genome_length,)
            The flat parameter vector loaded from disk, ready to pass to
            ``genome.forward(genome_vector, obs)``.

        Example
        -------
        >>> genome, params = Genome.load(
        ...     "logs/quad_cmaes/best_genome_final.npy",
        ...     input_dim=18, output_dim=4, hidden_dims=(32, 32),
        ... )
        >>> action = genome.forward(params, obs)
        """
        genome        = cls(input_dim, output_dim, hidden_dims,
                            activation, output_transform)
        raw           = np.load(path)
        genome_vector = jnp.array(raw, dtype=jnp.float32)

        expected = genome.genome_length
        if genome_vector.shape[0] != expected:
            raise ValueError(
                f"Loaded genome has length {genome_vector.shape[0]}, "
                f"but the specified architecture expects {expected}. "
                f"Check that input_dim/output_dim/hidden_dims match the "
                f"architecture used during training."
            )

        return genome, genome_vector