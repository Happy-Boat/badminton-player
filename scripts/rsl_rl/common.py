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


def load_interception_warmstart(runner, checkpoint):
    """Expand an MLP checkpoint while preserving its actor and value outputs."""
    import torch

    policy = getattr(runner.alg, "policy", None)
    if policy is None:
        raise ValueError("Interception warm start requires the combined RSL-RL MLP actor-critic.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    old = dict(saved.get("model_state_dict", saved))
    new = policy.state_dict()
    if "std" in old and "log_std" in new:
        old["log_std"] = old.pop("std").clamp_min(1e-6).log()
    elif "log_std" in old and "std" in new:
        old["std"] = old.pop("log_std").exp()
    if set(old) != set(new) or "actor.0.weight" not in old or "critic.0.weight" not in old:
        raise ValueError("Warm-start checkpoint must have the same MLP architecture and normalizers.")
    actor_dim = old["actor.0.weight"].shape[1]
    new_dim = new["actor.0.weight"].shape[1]
    if actor_dim == new_dim:
        policy.load_state_dict(old)
        return
    added = new_dim - actor_dim
    if added != 8:
        raise ValueError(f"Expected eight additional interception features, found {added}.")
    for name, target in new.items():
        source = old[name]
        if source.shape == target.shape:
            new[name] = source
            continue
        if source.ndim != 2 or target.shape != (source.shape[0], source.shape[1] + added) or not (
            name in ("actor.0.weight", "critic.0.weight")
            or name.startswith(("actor_obs_normalizer.", "critic_obs_normalizer."))
        ):
            raise ValueError(f"Incompatible warm-start tensor {name}: {source.shape} -> {target.shape}")
        # The actor ends at actor_dim; the critic's privileged inputs start
        # there and must shift so their existing weights keep the same meaning.
        graft = target.clone()
        graft[:, :actor_dim] = source[:, :actor_dim]
        graft[:, new_dim:] = source[:, actor_dim:]
        if name.endswith(".weight"):
            graft[:, actor_dim:new_dim] = 0.0
        new[name] = graft
    policy.load_state_dict(new)
