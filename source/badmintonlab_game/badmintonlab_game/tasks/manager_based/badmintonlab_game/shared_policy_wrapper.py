"""Expose both players of each court as samples for one shared policy."""

from __future__ import annotations

import gymnasium as gym
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class SharedPolicyVecEnvWrapper(VecEnv):
    """Expose N two-player courts as 2N independent samples to RSL-RL."""

    def __init__(self, env: gym.Env, clip_actions: float | None = None):
        self.env = env
        self.clip_actions = clip_actions
        self.device = self.unwrapped.device
        self.court_count = self.unwrapped.num_envs
        self.num_envs = 2 * self.court_count
        self.num_actions = self.unwrapped.single_agent_action_dim
        self.max_episode_length = self.unwrapped.max_episode_length
        self.env.reset()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def cfg(self):
        return self.unwrapped.cfg

    @property
    def episode_length_buf(self):
        return self.unwrapped.episode_length_buf.repeat(2)

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.unwrapped.episode_length_buf = value[: self.court_count]

    def seed(self, seed: int = -1):
        return self.unwrapped.seed(seed)

    def _agent_obs(self, obs_dict: dict[str, torch.Tensor]) -> TensorDict:
        policy = torch.cat((obs_dict["player_0"], obs_dict["player_1"]), dim=0)
        if "critic_0" in obs_dict:
            privileged = torch.cat((obs_dict["critic_0"], obs_dict["critic_1"]), dim=0)
            critic = torch.cat((policy, privileged), dim=-1)
        else:
            critic = policy
        return TensorDict({"policy": policy, "critic": critic}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._agent_obs(self.unwrapped.observation_manager.compute())

    def reset(self):
        obs, extras = self.env.reset()
        return self._agent_obs(obs), extras

    def step(self, actions: torch.Tensor):
        if self.clip_actions is not None:
            actions = actions.clamp(-self.clip_actions, self.clip_actions)
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"Expected agent actions {(self.num_envs, self.num_actions)}, got {tuple(actions.shape)}")
        env_actions = torch.cat((actions[: self.court_count], actions[self.court_count :]), dim=-1)
        obs, _, terminated, truncated, extras = self.env.step(env_actions)
        rewards = self.unwrapped.agent_reward_buf.transpose(0, 1).reshape(-1)
        dones = (terminated | truncated).long().repeat(2)
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = truncated.repeat(2)
        return self._agent_obs(obs), rewards, dones, extras

    def close(self):
        return self.env.close()


class FrozenOpponentVecEnvWrapper(VecEnv):
    """Expose only the receiver as a training sample; the server is frozen.

    The opponent policy owns the serving side while the learner owns the
    receiving side. On reset the learner side is chosen as the receiver of the
    official opening, so every sample trains a real return against a fixed
    serving policy instead of letting both sides' gradients interfere.
    """

    def __init__(
        self,
        env: gym.Env,
        opponent_checkpoint: str,
        clip_actions: float | None = None,
        leg_action_scale: float = 1.0,
    ):
        self.env = env
        self.clip_actions = clip_actions
        self.device = self.unwrapped.device
        self.court_count = self.unwrapped.num_envs
        self.num_envs = self.court_count
        self.num_actions = self.unwrapped.single_agent_action_dim
        self.max_episode_length = self.unwrapped.max_episode_length
        self.opponent = torch.jit.load(opponent_checkpoint, map_location=self.device).eval()
        self._rows = torch.arange(self.num_envs, device=self.device)
        term = self.unwrapped.action_manager.get_term("player_0")
        names = list(term._joint_names)
        self.learner_action_mask = torch.ones(self.num_actions, device=self.device)
        for index, name in enumerate(names):
            if any(part in name for part in ("Hip", "Knee", "Ankle")):
                self.learner_action_mask[index] = leg_action_scale
        obs, _ = self.env.reset()
        self._raw_obs = obs
        self.learner_side = self._receiver_side()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def cfg(self):
        return self.unwrapped.cfg

    @property
    def episode_length_buf(self):
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1):
        return self.unwrapped.seed(seed)

    def _receiver_side(self) -> torch.Tensor:
        server = self.unwrapped.serve_server
        return torch.where(server >= 0, 1 - server, torch.zeros_like(server))

    def _select(self, obs: dict[str, torch.Tensor], side: torch.Tensor, prefix: str) -> torch.Tensor:
        first = obs[f"{prefix}0"]
        second = obs[f"{prefix}1"]
        return torch.where((side == 0).unsqueeze(-1), first, second)

    def _agent_obs(self, obs: dict[str, torch.Tensor]) -> TensorDict:
        policy = self._select(obs, self.learner_side, "player_")
        if "critic_0" in obs:
            privileged = self._select(obs, self.learner_side, "critic_")
            critic = torch.cat((policy, privileged), dim=-1)
        else:
            critic = policy
        return TensorDict({"policy": policy, "critic": critic}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._agent_obs(self.unwrapped.observation_manager.compute())

    def reset(self):
        obs, extras = self.env.reset()
        self._raw_obs = obs
        self.learner_side = self._receiver_side()
        return self._agent_obs(obs), extras

    def step(self, actions: torch.Tensor):
        if self.clip_actions is not None:
            actions = actions.clamp(-self.clip_actions, self.clip_actions)
        actions = actions * self.learner_action_mask
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"Expected agent actions {(self.num_envs, self.num_actions)}, got {tuple(actions.shape)}")
        learner_side = self.learner_side.clone()
        opponent_side = 1 - learner_side
        opponent_obs = self._select(self._raw_obs, opponent_side, "player_")
        with torch.inference_mode():
            opponent_actions = self.opponent(opponent_obs).to(device=self.device, dtype=actions.dtype)
        if self.clip_actions is not None:
            opponent_actions = opponent_actions.clamp(-self.clip_actions, self.clip_actions)
        env_actions = torch.zeros(
            (self.num_envs, 2, self.num_actions), device=self.device, dtype=actions.dtype
        )
        env_actions[self._rows, learner_side] = actions
        env_actions[self._rows, opponent_side] = opponent_actions
        obs, _, terminated, truncated, extras = self.env.step(env_actions.reshape(self.num_envs, -1))
        rewards = self.unwrapped.agent_reward_buf[self._rows, learner_side]
        done = terminated | truncated
        new_side = self._receiver_side()
        self.learner_side = torch.where(done, new_side, learner_side)
        self._raw_obs = obs
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        return self._agent_obs(obs), rewards, done.long(), extras

    def close(self):
        return self.env.close()
