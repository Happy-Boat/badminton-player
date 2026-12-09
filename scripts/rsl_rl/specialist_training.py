"""Keep PPO's policy gradients on the actions that the learner executes."""

import torch
from torch.distributions import Normal


def mask_inactive_policy_actions(policy) -> None:
    """Use a parameter-independent distribution for the frozen partner's turns."""
    if policy.is_recurrent:
        raise ValueError("Specialist training requires the feed-forward actor-critic.")
    act = policy.act

    def act_specialist(obs, **kwargs):
        sampled = act(obs, **kwargs)
        # RSL-RL rollout storage may cast observation flags to float.
        active = obs["specialist_active"].bool()
        mean = policy.action_mean
        std = policy.action_std
        # PPO calls this on rollout collection and again on PPO minibatches.
        # The fixed distribution makes inactive likelihood ratios exactly one
        # and leaves the critic free to learn the value of the full rally.
        policy.distribution = Normal(torch.where(active, mean, 0.0), torch.where(active, std, 1.0))
        return torch.where(active, sampled, 0.0)

    def update_specialist_normalization(obs):
        if policy.actor_obs_normalization:
            rows = obs["specialist_active"].squeeze(-1).nonzero(as_tuple=True)[0]
            if rows.numel():
                policy.actor_obs_normalizer.update(policy.get_actor_obs(obs)[rows])
        if policy.critic_obs_normalization:
            policy.critic_obs_normalizer.update(policy.get_critic_obs(obs))

    policy.act = act_specialist
    policy.update_normalization = update_specialist_normalization
