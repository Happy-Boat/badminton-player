"""Expose both players of each court as samples for one shared policy."""

from __future__ import annotations

import gymnasium as gym
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .actor_inputs import OpponentInvariantObservation, own_serve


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
        self.actor_inputs = (
            OpponentInvariantObservation().to(self.device)
            if getattr(self.cfg, "opponent_invariant_actor", False) else None
        )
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
        raw = torch.cat((obs_dict["player_0"], obs_dict["player_1"]), dim=0)
        if "critic_0" in obs_dict:
            privileged = torch.cat((obs_dict["critic_0"], obs_dict["critic_1"]), dim=0)
            critic = torch.cat((raw, privileged), dim=-1)
        else:
            critic = raw
        policy = self.actor_inputs(raw) if self.actor_inputs is not None else raw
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
    """Expose one PPO learner per court against frozen opponents.

    The original single-server mode trains the receiver. Pool mode samples
    opponents and player sides per rally and trains both serving and receiving.
    """

    def __init__(
        self,
        env: gym.Env,
        opponent_checkpoint: str | list[str],
        clip_actions: float | None = None,
        leg_action_scale: float = 1.0,
        specialist: str | None = None,
        partner_checkpoint: str | None = None,
    ):
        self.env = env
        self.clip_actions = clip_actions
        self.device = self.unwrapped.device
        self.court_count = self.unwrapped.num_envs
        self.num_envs = self.court_count
        self.num_actions = self.unwrapped.single_agent_action_dim
        self.max_episode_length = self.unwrapped.max_episode_length
        self.pool_mode = isinstance(opponent_checkpoint, list)
        self.specialist = specialist
        self.actor_inputs = (
            OpponentInvariantObservation().to(self.device)
            if getattr(self.cfg, "opponent_invariant_actor", False) else None
        )
        paths = opponent_checkpoint if self.pool_mode else [opponent_checkpoint]
        if not paths:
            raise ValueError("Pass at least one TorchScript opponent.")
        self.opponents = [torch.jit.load(path, map_location=self.device).eval() for path in paths]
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
        self._opponent_index = torch.zeros_like(self.learner_side)
        sample = obs["player_0"][:1]
        self.partner = None
        if specialist is not None:
            if specialist not in ("serve", "rally") or not self.pool_mode or partner_checkpoint is None:
                raise ValueError("Specialist training requires a frozen partner and an opponent pool.")
            self.partner = torch.jit.load(partner_checkpoint, map_location=self.device).eval()
            self.partner_width = self._opponent_width(self.partner, sample, partner_checkpoint)
        self._opponent_widths = (
            [self._opponent_width(policy, sample, path) for policy, path in zip(self.opponents, paths)]
            if self.pool_mode else [sample.shape[-1]]
        )
        if self.pool_mode:
            self._sample_matchups(self._rows)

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

    def _sample_matchups(self, rows: torch.Tensor) -> None:
        side = torch.randint(2, (rows.numel(),), device=self.device)
        # In opening drills the learner owns the rewarded skill. In full
        # rallies it sees both roles against each frozen policy.
        raw = self.unwrapped
        practice_owner = torch.where(raw.serve_active[rows], raw.serve_server[rows], raw.initial_hitter[rows])
        self.learner_side[rows] = torch.where(raw._shuttle_level[rows] < 0, practice_owner, side)
        if self.specialist == "serve":
            self.learner_side[rows] = torch.where(raw.serve_active[rows], raw.serve_server[rows], side)
        self._opponent_index[rows] = torch.randint(len(self.opponents), (rows.numel(),), device=self.device)

    @torch.inference_mode()
    def _opponent_width(self, policy, sample: torch.Tensor, path: str) -> int:
        widths = (132, 124) if sample.shape[-1] == 132 else (sample.shape[-1],)
        for width in widths:
            try:
                result = policy(sample[:, :width])
            except (RuntimeError, torch.jit.Error):
                continue
            if result.shape != (1, self.num_actions) or not torch.isfinite(result).all():
                raise ValueError(f"Opponent {path} must return {self.num_actions} finite actions per player.")
            return width
        raise ValueError(f"Opponent {path} cannot accept one of these observation sizes: {widths}.")

    @torch.inference_mode()
    def _opponent_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if len(self.opponents) == 1:
            return self.opponents[0](obs[:, :self._opponent_widths[0]]).to(actions)
        output = torch.empty_like(actions)
        for index, (policy, width) in enumerate(zip(self.opponents, self._opponent_widths)):
            rows = (self._opponent_index == index).nonzero(as_tuple=True)[0]
            if rows.numel():
                output[rows] = policy(obs[rows, :width]).to(actions)
        return output

    def _select(self, obs: dict[str, torch.Tensor], side: torch.Tensor, prefix: str) -> torch.Tensor:
        first = obs[f"{prefix}0"]
        second = obs[f"{prefix}1"]
        return torch.where((side == 0).unsqueeze(-1), first, second)

    def _agent_obs(self, obs: dict[str, torch.Tensor]) -> TensorDict:
        raw = self._select(obs, self.learner_side, "player_")
        if "critic_0" in obs:
            privileged = self._select(obs, self.learner_side, "critic_")
            critic = torch.cat((raw, privileged), dim=-1)
        else:
            critic = raw
        policy = self.actor_inputs(raw) if self.actor_inputs is not None else raw
        values = {"policy": policy, "critic": critic}
        if self.specialist is not None:
            values["specialist_active"] = self._specialist_active(raw)[:, None]
        return TensorDict(values, batch_size=[self.num_envs])

    def _specialist_active(self, raw: torch.Tensor) -> torch.Tensor:
        serving = own_serve(raw)
        return serving if self.specialist == "serve" else ~serving

    @torch.inference_mode()
    def _dispatch_specialist(self, actions: torch.Tensor) -> torch.Tensor:
        if self.partner is None:
            return actions
        raw = self._select(self._raw_obs, self.learner_side, "player_")
        rows = (~self._specialist_active(raw)).nonzero(as_tuple=True)[0]
        if rows.numel():
            actions = actions.clone()
            fallback = self.partner(raw[rows, :self.partner_width]).to(actions)
            if self.clip_actions is not None:
                fallback = fallback.clamp(-self.clip_actions, self.clip_actions)
            actions[rows] = fallback
        return actions

    def get_observations(self):
        self._raw_obs = self.unwrapped.observation_manager.compute()
        return self._agent_obs(self._raw_obs)

    def reset(self):
        obs, extras = self.env.reset()
        self._raw_obs = obs
        self.learner_side = self._receiver_side()
        if self.pool_mode:
            self._sample_matchups(self._rows)
        return self._agent_obs(obs), extras

    def step(self, actions: torch.Tensor):
        if self.clip_actions is not None:
            actions = actions.clamp(-self.clip_actions, self.clip_actions)
        actions = actions * self.learner_action_mask
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"Expected agent actions {(self.num_envs, self.num_actions)}, got {tuple(actions.shape)}")
        actions = self._dispatch_specialist(actions)
        learner_side = self.learner_side.clone()
        opponent_side = 1 - learner_side
        opponent_obs = self._select(self._raw_obs, opponent_side, "player_")
        opponent_actions = self._opponent_actions(opponent_obs, actions)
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
        if self.pool_mode:
            rows = done.nonzero(as_tuple=True)[0]
            if rows.numel():
                self._sample_matchups(rows)
        else:
            self.learner_side = torch.where(done, self._receiver_side(), learner_side)
        self._raw_obs = obs
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        return self._agent_obs(obs), rewards, done.long(), extras

    def close(self):
        return self.env.close()
