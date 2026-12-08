import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, RepresentationValue, Critic, RepresentationDecoder


class AdaptFlowAgent(flax.struct.PyTreeNode):
    """AdaptFlow agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)
    
    def rep_loss(self, batch, grad_params):
        """Compute the IVL loss for the representation value function.

        The value function is parameterized by the representation phi and psi.
        """
        # Rep value loss.
        (next_v1_t, next_v2_t) = self.network.select('target_rep_value')(batch['next_observations'], batch['value_goals'], value_only=True)
        next_v_t = jnp.minimum(next_v1_t, next_v2_t)
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v_t

        (v1_t, v2_t) = self.network.select('target_rep_value')(batch['observations'], batch['value_goals'], value_only=True)
        v_t = (v1_t + v2_t) / 2
        adv = q - v_t

        q1 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v1_t
        q2 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v2_t
        (v1, v2), obs_reps, goal_reps = self.network.select('rep_value')(batch['observations'], batch['value_goals'], params=grad_params)
        v = (v1 + v2) / 2

        value_loss1 = self.expectile_loss(adv, q1 - v1, self.config['expectile']).mean()
        value_loss2 = self.expectile_loss(adv, q2 - v2, self.config['expectile']).mean()
        value_loss = value_loss1 + value_loss2

        # Rep reconstruction loss.
        recon_observations, recon_goals = self.network.select('rep_decoder')(obs_reps, goal_reps, params=grad_params)

        obs_recon_loss = jnp.square(recon_observations - batch['observations']).mean()
        goal_recon_loss = jnp.square(recon_goals - batch['value_goals']).mean()
        recon_loss = obs_recon_loss + goal_recon_loss
        
        # Total rep loss.
        rep_loss = value_loss + self.config['rep_reconstruction'] * recon_loss

        return rep_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
            'recon_loss': recon_loss,
        }

    def critic_loss(self, batch, grad_params):
        """Distill value to critic."""
        obs_reps, goal_reps = self.network.select('target_rep_value')(batch['observations'], batch['value_goals'], rep_only=True)

        next_vs = self.network.select('target_rep_value')(batch['next_observations'], batch['value_goals'], value_only=True)
        next_v = next_vs.mean(axis=0)

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v

        q = self.network.select('critic')(batch['observations'], batch['actions'], goal_reps, params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_loss(self, batch, grad_params, rng):
        """Compute the FQL actor loss."""
        batch_size, action_dim = batch['actions'].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        # BC flow loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        obs_reps, goal_reps = self.network.select('target_rep_value')(batch['observations'], batch['actor_goals'], rep_only=True)

        pred = self.network.select('actor_bc_flow')(x_t, batch['observations'], obs_reps, goal_reps, t, params=grad_params)
        bc_flow_loss = jnp.mean((pred - vel) ** 2)

        # Distillation loss.
        rng, noise_rng = jax.random.split(rng)
        noises = jax.random.normal(noise_rng, (batch_size, action_dim))
        target_flow_actions = self.compute_flow_actions(noises, batch['observations'], obs_reps, goal_reps)
        actor_actions = self.network.select('actor_onestep_flow')(noises, batch['observations'], obs_reps, goal_reps, params=grad_params)
        distill_loss = jnp.mean((actor_actions - target_flow_actions) ** 2)

        # Q loss.
        actor_actions = jnp.clip(actor_actions, -1, 1)
        q = self.network.select('critic')(batch['observations'], actor_actions, goal_reps)

        q_loss = -q.mean()
        if self.config['normalize_q_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean() + 1e-6)
            q_loss = lam * q_loss
        
        # Total loss.
        actor_loss = bc_flow_loss + self.config['alpha'] * distill_loss + q_loss

        return actor_loss, {
            'actor_loss': actor_loss,
            'bc_flow_loss': bc_flow_loss,
            'distill_loss': distill_loss,
            'q_loss': q_loss,
            'q': q.mean(),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng = jax.random.split(rng)

        rep_loss, rep_info = self.rep_loss(batch, grad_params)
        for k, v in rep_info.items():
            info[f'rep/{k}'] = v

        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = rep_loss + critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'rep_value')

        return self.replace(rng=new_rng, network=new_network), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the one-step policy."""
        action_seed, noise_seed = jax.random.split(seed)
        noises = jax.random.normal(
            action_seed,
            (
                *observations.shape[: -len(self.config['ob_dims'])],
                self.config['action_dim'],
            ),
        )
        obs_reps, goal_reps = self.network.select('rep_value')(observations, goals, rep_only=True)
        actions = self.network.select('actor_onestep_flow')(noises, observations, obs_reps, goal_reps)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def compute_flow_actions(
        self,
        noises,
        observations,
        obs_reps,
        goal_reps,
    ):
        """Compute actions from the BC flow model using the Euler method."""
        if self.config['encoder'] is not None:
            observations = self.network.select('actor_bc_flow_encoder')(observations)
        actions = noises
        # Euler method.
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('actor_bc_flow')(actions, observations, obs_reps, goal_reps, t, is_encoded=True)
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]
        ex_reps = jnp.zeros(shape=(1, config['rep_dim']))

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['actor_bc_flow'] = encoder_module()
            encoders['actor_onestep_flow'] = encoder_module()
            encoders['critic'] = encoder_module()

        # Define networks.
        actor_bc_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            latent_dim=config['rep_dim'],
            layer_norm=config['layer_norm'],
            zero_out=True,
            encoder=encoders.get('actor_bc_flow'),
        )
        actor_onestep_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            latent_dim=config['rep_dim'],
            layer_norm=config['layer_norm'],
            encoder=encoders.get('actor_onestep_flow'),
        )
        rep_value_def = RepresentationValue(
            hidden_dims=config['rep_hidden_dims'],
            latent_dim=config['rep_dim'],
            layer_norm=config['layer_norm'],
            rep_asymmetric=config['rep_asymmetric'],
            ensemble=True,
        )
        critic_def = Critic(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=0,
            encoder=encoders.get('critic'),
        )
        rep_decoder_def = RepresentationDecoder(
            hidden_dims=config['dec_hidden_dims'],
            output_dim=ob_dims[0],
            activate_final=False,
            layer_norm=config['layer_norm'],
            rep_asymmetric=config['rep_asymmetric'],
        )
        
        network_info = dict(
            actor_bc_flow=(actor_bc_flow_def, (ex_actions, ex_observations, ex_reps, ex_reps, ex_times)),
            actor_onestep_flow=(actor_onestep_flow_def, (ex_actions, ex_observations, ex_reps, ex_reps)),
            rep_value=(rep_value_def, (ex_observations, ex_observations)),
            target_rep_value=(copy.deepcopy(rep_value_def), (ex_observations, ex_observations)),
            critic=(critic_def, (ex_observations, ex_actions, ex_reps)),
            rep_decoder=(rep_decoder_def, (ex_reps, ex_reps)),
        )
        if encoders.get('actor_bc_flow') is not None:
            # Add actor_bc_flow_encoder to ModuleDict to make it separately callable.
            network_info['actor_bc_flow_encoder'] = (encoders.get('actor_bc_flow'), (ex_observations,))
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_rep_value'] = params['modules_rep_value']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='adaptflow',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (will be set automatically).
            lr=3e-4,  # Learning rate.
            batch_size=512,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            rep_hidden_dims=(512, 512, 512),  # Rep network hidden dimensions.
            dec_hidden_dims=(256, 256),  # Rep decoder network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            alpha=10.0,  # BC coefficient (need to be tuned for each environment).
            flow_steps=10,  # Number of flow steps.
            expectile=0.7,  # IVL expectile.
            rep_dim=256,  # Observations/state representation dimension.
            rep_asymmetric=False,  # Whether to use asymmetric representation encoder.
            rep_reconstruction=1.0,  # Reconstruction loss coefficient.
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            value_p_curgoal=0.2,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.3,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=True,  # Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as reward.
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.
            what=ml_collections.config_dict.placeholder(str),
        )
    )
    return config
