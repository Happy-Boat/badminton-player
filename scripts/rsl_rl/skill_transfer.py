"""Transfer opening skills from independent policies during planned PPO."""

from __future__ import annotations

import torch
from export_torchscript import build_policy
from torch import nn
from torch.nn import functional as F


def opening_teacher_masks(court, learner_side=None):
    """Select the actor responsible for the first serve or ball-machine return."""
    on_turn = court.next_hitter
    live = ~court.rally_resolved
    serving = live & court.serve_active & court.serve_pending & (court.last_hitter < 0) & (on_turn == court.serve_server)
    receiving = (
        live & ~court.serve_active & (court._shuttle_shot >= 0) & ~court.contact_practice
        & (on_turn == court.initial_hitter) & ~court.hit_count.any(dim=-1)
    )
    upright = ~court._currently_fallen.gather(1, on_turn[:, None]).squeeze(1)

    def rows(mask):
        mask = mask & upright
        if learner_side is not None:
            return mask & (on_turn == learner_side)
        return torch.cat((mask & (on_turn == 0), mask & (on_turn == 1)))

    return {"serve": rows(serving), "receive": rows(receiving)}


@torch.no_grad()
def load_teacher(path, sample, action_dim: int, activation: str):
    """Read a full native MLP or an exported deterministic TorchScript actor."""
    path = str(path)
    try:
        teacher = torch.jit.load(path, map_location=sample.device)
    except (RuntimeError, ValueError):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        state = saved.get("model_state_dict", saved)
        policy = build_policy(state, activation)
        teacher = nn.Sequential(policy.actor_obs_normalizer, policy.actor).to(sample.device)
    teacher.eval()
    for width in (132, 124):
        if width > sample.shape[-1]:
            continue
        try:
            action = teacher(sample[:, :width])
        except (RuntimeError, torch.jit.Error):
            continue
        if isinstance(action, torch.Tensor) and action.shape == (sample.shape[0], action_dim):
            if bool(torch.isfinite(action).all()):
                return teacher, width
    raise ValueError(f"Teacher {path} must take 124 or 132 features and return {action_dim} finite actions.")


class OpeningSkillTransfer:
    """Query teachers on sampled PPO states and update the actor after PPO."""

    def __init__(self, runner, paths, updates: int, activation: str, clip_actions: float | None):
        if runner.alg.policy.is_recurrent:
            raise ValueError("Opening teachers require the shared MLP student.")
        self.runner = runner
        self.updates = updates
        self.completed = 0
        self.clip_actions = clip_actions
        self.step = 0
        self.frames = {role: [] for role in paths}
        sample = runner.env.get_observations()
        width = sample["policy"].shape[-1]
        raw = sample["critic"][:1, :width].to(runner.device)
        self.teachers = {
            role: load_teacher(path, raw, runner.env.num_actions, activation) for role, path in paths.items()
        }

    @property
    def active(self):
        return self.completed < self.updates

    def record(self, observations):
        self.step += 1
        if (self.step - 1) % 4:
            return
        env = self.runner.env
        masks = opening_teacher_masks(env.unwrapped, getattr(env, "learner_side", None))
        student = observations["policy"]
        for role, (_, width) in self.teachers.items():
            rows = masks[role].to(student.device).nonzero(as_tuple=True)[0]
            if len(rows) > 128:
                rows = rows[torch.randperm(len(rows), device=rows.device)[:128]]
            if len(rows):
                # Critic prefix contains original observations for the frozen
                # teacher. The learner keeps its opponent-independent inputs.
                self.frames[role].append((student[rows], observations["critic"][rows, :width]))

    def update(self):
        policy = self.runner.alg.policy
        optimizer = self.runner.alg.optimizer
        losses = {}
        for role, (teacher, _) in self.teachers.items():
            frames = self.frames[role]
            if not frames:
                losses[f"teacher_{role}_samples"] = 0
                continue
            student, raw = (torch.cat(batch) for batch in zip(*frames))
            frames.clear()
            with torch.no_grad():
                target = teacher(raw)
                finite = torch.isfinite(target).all(dim=-1)
                if self.clip_actions is not None:
                    target = target.clamp(-self.clip_actions, self.clip_actions)
            prediction = policy.actor(policy.actor_obs_normalizer(student))
            target = torch.where(finite[:, None], target, prediction.detach())
            per_row = F.smooth_l1_loss(prediction, target, reduction="none").mean(dim=-1)
            count = finite.sum()
            loss = per_row.sum() / count.clamp_min(1)
            losses[f"teacher_{role}"] = loss
            losses[f"teacher_{role}_samples"] = int(count)

        terms = [loss for name, loss in losses.items() if not name.endswith("_samples") and losses[f"{name}_samples"]]
        if terms:
            weight = 0.5 * (1.0 - self.completed / self.updates)
            optimizer.zero_grad(set_to_none=True)
            (weight * torch.stack(terms).mean()).backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), self.runner.alg.max_grad_norm)
            optimizer.step()
        self.completed += 1
        return {name: value.item() if isinstance(value, torch.Tensor) else value for name, value in losses.items()}

    def attach(self):
        algorithm = self.runner.alg
        act = algorithm.act
        update = algorithm.update

        def act_with_demos(obs):
            if self.active:
                self.record(obs)
            return act(obs)

        def update_with_demos():
            losses = update()
            if self.active:
                losses.update(self.update())
            return losses

        algorithm.act = act_with_demos
        algorithm.update = update_with_demos
