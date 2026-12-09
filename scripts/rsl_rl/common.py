"""RSL-RL API adapters shared by training and playback."""

from importlib.metadata import version
from inspect import signature

from packaging.version import Version


def prepare_agent_cfg(cfg):
    """Migrate the Isaac Lab runner config when the installed release requires it."""
    installed_version = version("rsl-rl-lib")
    if Version(installed_version) < Version("3.0.1"):
        raise RuntimeError(f"RSL-RL >= 3.0.1 is required; found {installed_version}.")
    try:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    except ImportError:
        return cfg
    return handle_deprecated_rsl_rl_cfg(cfg, installed_version)


def load_weights(runner, checkpoint):
    """Load a native checkpoint without restoring training state for playback."""
    if "load_cfg" in signature(runner.load).parameters:
        runner.load(checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
    else:
        runner.load(checkpoint, load_optimizer=False)


def _warmstart_group(old, new, group: str, actor_dim: int, new_dim: int) -> dict:
    prefixes = (f"{group}.", f"{group}_obs_normalizer.")
    keys = {name for name in new if name.startswith(prefixes)}
    if keys != {name for name in old if name.startswith(prefixes)}:
        raise ValueError(f"Checkpoint {group} uses a different MLP layout or normalizer.")
    result = {}
    added = new_dim - actor_dim
    first_layer = f"{group}.0.weight"
    if first_layer not in keys or new[first_layer].shape[1] != old[first_layer].shape[1] + added:
        raise ValueError(f"Checkpoint {group} has different observation inputs.")
    for name in keys:
        target = new[name]
        source = old[name]
        if source.shape == target.shape:
            result[name] = source
            continue
        if source.ndim != 2 or target.shape != (source.shape[0], source.shape[1] + added) or not (
            name == f"{group}.0.weight" or name.startswith(prefixes[1])
        ):
            raise ValueError(f"Incompatible warm-start tensor {name}: {source.shape} -> {target.shape}")
        # The actor ends at actor_dim; the critic's privileged inputs start
        # there and must shift so their existing weights keep the same meaning.
        graft = target.clone()
        graft[:, :actor_dim] = source[:, :actor_dim]
        graft[:, new_dim:] = source[:, actor_dim:]
        if name.endswith(".weight"):
            graft[:, actor_dim:new_dim] = 0.0
        result[name] = graft
    return result


def load_interception_warmstart(runner, checkpoint) -> bool:
    """Restore the actor and restore the critic when its observation layout agrees."""
    import torch

    policy = getattr(runner.alg, "policy", None)
    if policy is None or policy.is_recurrent:
        raise ValueError("Interception warm start requires the combined RSL-RL MLP actor-critic.")
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except RuntimeError as exc:
        if "TorchScript" in str(exc):
            raise ValueError("Use exported TorchScript weights as --serve-teacher or --receive-teacher.") from exc
        raise
    old = saved.get("model_state_dict", saved)
    new = policy.state_dict()
    if "actor.0.weight" not in old or "actor.0.weight" not in new:
        raise ValueError("A native MLP checkpoint is required for --warm-start. Use exported actors as teachers.")
    actor_dim = old["actor.0.weight"].shape[1]
    new_dim = new["actor.0.weight"].shape[1]
    if (actor_dim, new_dim) not in ((124, 124), (132, 132), (124, 132)):
        raise ValueError(f"Incompatible actor observations: {actor_dim} -> {new_dim}; expected 124 or 132 inputs.")
    new.update(_warmstart_group(old, new, "actor", actor_dim, new_dim))
    critic_restored = True
    try:
        new.update(_warmstart_group(old, new, "critic", actor_dim, new_dim))
    except ValueError as exc:
        critic_restored = False
        print(f"[INFO] Warm start uses a fresh critic: {exc}", flush=True)
    for name, alternate in (("log_std", "std"), ("std", "log_std")):
        if name not in new:
            continue
        noise = old.get(name)
        if noise is None and alternate in old:
            source = old[alternate]
            noise = source.clamp_min(1e-6).log() if name == "log_std" else source.exp()
        if noise is not None and noise.shape == new[name].shape:
            new[name] = noise
    policy.load_state_dict(new)
    return critic_restored
