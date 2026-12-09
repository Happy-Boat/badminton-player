# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 100000
    save_interval = 25
    experiment_name = "badmintonlab_game"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = 2.0
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.3,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0004,
        num_learning_epochs=5,
        num_mini_batches=16,
        # 2026-11-01: the serve fine-tune at 2e-4 moved outgoing speed only
        # ~0.02 per 20 iterations (a 0.65 m block was the stable optimum).
        # The block is now punished, so a 2x step is safe and halves the time
        # to discover a real swing.
        learning_rate=4.0e-4,
        schedule="fixed",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=True,
    )


@configclass
class PPORunnerRecurrentCfg(RslRlOnPolicyRunnerCfg):
    """GRU actor-critic for the history-aware L/F/machine curriculum.

    The 2026-11-05 single-policy experiments showed the frame-stacked-free MLP
    trades L0 for F3; a recurrent encoder gets the last ~0.6 s of ball motion
    and body state explicitly instead of relying on the hand-built
    ``shuttle_prediction``.  One GRU layer is used on both actor and critic.
    """

    num_steps_per_env = 32
    max_iterations = 100000
    save_interval = 25
    experiment_name = "badmintonlab_gru"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = 2.0
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=0.3,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
        rnn_type="gru",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0004,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=True,
    )
