from typing import Any, Optional, Sequence

import distrax
import flax.linen as nn
import jax.numpy as jnp


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0, 'intermediates': 0},
        split_rngs={'params': True},
        in_axes=in_axes,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class Identity(nn.Module):
    """Identity layer."""

    def __call__(self, x):
        return x


class LogParam(nn.Module):
    """Scalar parameter module with log scale."""

    init_value: float = 1.0

    @nn.compact
    def __call__(self):
        log_value = self.param('log_value', init_fn=lambda key: jnp.full((), jnp.log(self.init_value)))
        return jnp.exp(log_value)


class TransformedWithMode(distrax.Transformed):
    """Transformed distribution with mode calculation."""

    def mode(self):
        return self.bijector.forward(self.distribution.mode())


class LengthNormalize(nn.Module):
    """Length normalization layer.

    It normalizes the input along the last dimension to have a length of sqrt(dim).
    """

    @nn.compact
    def __call__(self, x):
        return x / jnp.linalg.norm(x, axis=-1, keepdims=True) * jnp.sqrt(x.shape[-1])


class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        output_dim: Output embedding dimension.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
        zero_out: Whether to zero-out the final layer.
    """

    hidden_dims: Sequence[int]
    output_dim: int
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False
    zero_out: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = self.activations(x)
        if self.zero_out:
            x = nn.Dense(self.output_dim, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)(x)
        else:
            x = nn.Dense(self.output_dim, kernel_init=self.kernel_init)(x)
        if self.activate_final:
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = self.activations(x)
        return x


class Actor(nn.Module):
    """Gaussian actor network.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        log_std_min: Minimum value of log standard deviation.
        log_std_max: Maximum value of log standard deviation.
        tanh_squash: Whether to squash the action with tanh.
        state_dependent_std: Whether to use state-dependent standard deviation.
        const_std: Whether to use constant standard deviation.
        final_fc_init_scale: Initial scale of the final fully-connected layer.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    log_std_min: Optional[float] = -5
    log_std_max: Optional[float] = 2
    tanh_squash: bool = False
    state_dependent_std: bool = False
    const_std: bool = True
    final_fc_init_scale: float = 1e-2
    encoder: nn.Module = None

    def setup(self):
        self.actor_net = MLP(self.hidden_dims, activate_final=True, layer_norm=self.layer_norm)
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        if self.state_dependent_std:
            self.log_std_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        else:
            if not self.const_std:
                self.log_stds = self.param('log_stds', nn.initializers.zeros, (self.action_dim,))

    def __call__(
        self,
        observations,
        temperature=1.0,
    ):
        """Return action distributions.

        Args:
            observations: Observations.
            temperature: Scaling factor for the standard deviation.
        """
        if self.encoder is not None:
            inputs = self.encoder(observations)
        else:
            inputs = observations
        outputs = self.actor_net(inputs)

        means = self.mean_net(outputs)
        if self.state_dependent_std:
            log_stds = self.log_std_net(outputs)
        else:
            if self.const_std:
                log_stds = jnp.zeros_like(means)
            else:
                log_stds = self.log_stds

        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)

        distribution = distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)
        if self.tanh_squash:
            distribution = TransformedWithMode(distribution, distrax.Block(distrax.Tanh(), ndims=1))

        return distribution


class Value(nn.Module):
    """Goal-conditioned value V(s, g) network.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = False
    num_ensembles: int = 2
    encoder: nn.Module = None

    def setup(self):
        mlp_class = MLP
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        self.value_net = mlp_class(self.hidden_dims, output_dim=1, activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, observations, goals):
        """Return goal-conditioned state values.

        Args:
            observations: Observations.
            goals: Goals.
        """
        if self.encoder is not None:
            observations = self.encoder(observations)
        inputs = [observations, goals]
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs).squeeze(-1)

        return v


class Critic(nn.Module):
    """Goal-conditioned critic Q(s, a, psi(g)) network.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True
    num_ensembles: int = 2
    encoder: nn.Module = None

    def setup(self):
        mlp_class = MLP
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        self.critic_net = mlp_class(self.hidden_dims, output_dim=1, activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, observations, actions, goal_reps):
        """Return goal-conditioned state-action values.
        Args:
            observations: Observations.
            actions: Actions.
            goals: Goals.
        """
        if self.encoder is not None:
            observations = self.encoder(observations)
        inputs = jnp.concatenate([observations, actions, goal_reps], axis=-1)

        q = self.critic_net(inputs).squeeze(-1)

        return q


class ActorVectorField(nn.Module):
    """Actor vector field network for flow matching.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        latent_dim: Representation dimension.
        layer_norm: Whether to apply layer normalization.
        zero_out: Whether to zero-out the final layer of the network.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    latent_dim: int
    layer_norm: bool = False
    zero_out: bool = False
    encoder: nn.Module = None

    def setup(self) -> None:
        self.act_embedding = nn.Dense(self.latent_dim, kernel_init=default_init())
        self.obs_embedding = nn.Dense(self.latent_dim, kernel_init=default_init())
        self.obs_layernorm = nn.LayerNorm()
        self.act_layernorm = nn.LayerNorm(use_scale=False, use_bias=False)

        self.adaLN = AdaLN(self.hidden_dims, output_dim=2 * self.latent_dim, layer_norm=self.layer_norm)
        self.actor_net = MLP(self.hidden_dims, output_dim=self.action_dim, activate_final=False, layer_norm=self.layer_norm, zero_out=self.zero_out)

    @nn.compact
    def __call__(self, actions, observations, obs_reps, goal_reps, times=None, is_encoded=False):
        """Return the vectors at the given actions, states, goals, and times (optional).

        Args:
            actions: Noises or actions.
            observations: Observations.
            obs_reps: Latent representations of observations.
            goal_reps: Latent representations of goals.
            times: Times (optional).
            is_encoded: Whether the observations are already encoded.
        """
        adaLN_params = self.adaLN(obs_reps, goal_reps, times)
        gamma, beta = jnp.split(adaLN_params, 2, axis=-1)

        actions = self.act_embedding(actions)
        observations = self.obs_embedding(observations)
        
        actions = (1 + gamma) * self.act_layernorm(actions) + beta  # Adaptive layer normalization for noise/action in latent space.
        observations = self.obs_layernorm(observations)
        
        inputs = jnp.concatenate([actions, observations], axis=-1)
        
        a = self.actor_net(inputs)

        return a


class AdaLN(nn.Module):
    """AdaLN module.

    This module produces consists of context embedder, time embedder, and adaLN head which generates adaLN parameters gamma and beta.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        output_dim: Output embedding dimension.
        latent_dim: Representation dimension.
        layer_norm: Whether to apply layer normalization.
        activations: Activation function.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    output_dim: int
    layer_norm: bool = False
    activations: Any = nn.silu
    encoder: nn.Module = None

    def setup(self):
        context_embedder = MLP(self.hidden_dims[:-1], output_dim=self.hidden_dims[-1], activations=self.activations, activate_final=False, layer_norm=self.layer_norm)
        time_embedder = MLP((self.hidden_dims[0],), output_dim=self.hidden_dims[-1], activations=self.activations, activate_final=False, layer_norm=self.layer_norm)
        adaLN_head = nn.Dense(self.output_dim, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)
        
        self.context_embedder = context_embedder
        self.time_embedder = time_embedder
        self.adaLN_head = adaLN_head

    def sinusoidal_encoding(self, times, dim, max_period=10000):
        if len(times.shape) == 1:
            times = times[..., None]
        times = times * 1000

        half = dim // 2
        freqs = jnp.exp(-jnp.log(max_period) * jnp.arange(start=0, stop=half, dtype=jnp.float32) / half)
        args = times * freqs
        embedding = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
        
        if dim % 2:
            embedding = jnp.concatenate([embedding, jnp.zeros_like(embedding[:, :1])], axis=-1)
            
        return embedding

    def __call__(self, obs_reps, goal_reps, times=None):
        """Return adaLN parameters gamma, beta and alpha.

        Args:
            obs_reps: Latent representations of observations.
            goal_reps: Latent representations of goals.
            times: Flow matching timesteps (optional).
        """
        reps = jnp.concatenate([obs_reps, goal_reps], axis=-1)
        contexts = self.context_embedder(reps)

        if times is None:
            inputs = contexts
        if times is not None:
            times = self.sinusoidal_encoding(times, dim=64)
            times = self.time_embedder(times)
            inputs = contexts + times
        
        inputs = self.activations(inputs)
        adaLN_params = self.adaLN_head(inputs)

        return adaLN_params
    

class RepresentationValue(nn.Module):
    """Value function V(phi(s), psi(g)) parameterized as the function approximation of state & goal representations."""

    hidden_dims: Sequence[int]
    latent_dim: int
    layer_norm: bool = True
    rep_asymmetric: bool = False
    ensemble: bool = False

    def setup(self):
        mlp_module = MLP
        if self.ensemble:
            rep_module = ensemblize(mlp_module, 2)
            value_module = ensemblize(mlp_module, 2, in_axes=0)
        
        self.phi = rep_module(self.hidden_dims, output_dim=self.latent_dim, activate_final=False, layer_norm=self.layer_norm)
        if self.rep_asymmetric:
            self.psi = rep_module(self.hidden_dims, output_dim=self.latent_dim, activate_final=False, layer_norm=self.layer_norm)
        else:
            self.psi = self.phi
        self.length_norm = LengthNormalize()
        self.activation = nn.gelu
        self.value_net = value_module(self.hidden_dims, output_dim=1, activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, observations, goals, value_only=False, rep_only=False):
        """
        Return the value function parameterized by the representation phi and psi.
        """
        obs_reps = self.phi(observations)
        goal_reps = self.psi(goals)
        obs_reps = self.length_norm(obs_reps)
        goal_reps = self.length_norm(goal_reps)

        inputs = jnp.concatenate([obs_reps, goal_reps], axis=-1)

        inputs = self.activation(inputs)
        v = self.value_net(inputs).squeeze(-1)

        if value_only:
            return v
        if rep_only:
            if self.ensemble:
                return obs_reps.mean(axis=0), goal_reps.mean(axis=0)
            return obs_reps, goal_reps
        if self.ensemble:
            return v, obs_reps.mean(axis=0), goal_reps.mean(axis=0)
        return v, obs_reps, goal_reps


class RepresentationDecoder(nn.Module):
    """Representation Decoder for auxiliary reconstruction task."""

    hidden_dims: Sequence[int]
    output_dim: int
    activate_final: bool = False
    layer_norm: bool = True
    rep_asymmetric: bool = False

    def setup(self):
        self.obs_decoder = MLP(self.hidden_dims, output_dim=self.output_dim, activate_final=False, layer_norm=self.layer_norm)
        if self.rep_asymmetric:
            self.goal_decoder = MLP(self.hidden_dims, output_dim=self.output_dim, activate_final=False, layer_norm=self.layer_norm)
        else:
            self.goal_decoder = self.obs_decoder

    def __call__(self, obs_reps, goal_reps):
        """
        Return the reconstructed observations and goals.
        """
        recon_observations = self.obs_decoder(obs_reps)
        recon_goals = self.goal_decoder(goal_reps)

        return recon_observations, recon_goals
