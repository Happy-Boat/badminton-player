"""Rule regression tests for the training environment.

The hit detector is exercised with fake contact sensors and a fake shuttle
position, so the tests need the Isaac app only to construct the environment;
no physics is stepped.

Run:
    D:\\badminton\\run_train_py.bat tools\\test_rules.py
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

from isaaclab.app import AppLauncher

parser = __import__("argparse").ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import badmintonlab_game.tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config


class FakeContact:
    def __init__(self, num_envs: int, device):
        self.data = SimpleNamespace(force_matrix_w=torch.zeros((num_envs, 1, 1, 3), device=device))

    def set_force(self, value: float) -> None:
        self.data.force_matrix_w[:, 0, 0, 0] = value


class Checks:
    def __init__(self, env):
        self.env = env
        self.failures: list[str] = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"[PASS] {name}")
        else:
            print(f"[FAIL] {name} {detail}")
            self.failures.append(name)


@hydra_task_config("BadmintonLab-Game", "")
def main(env_cfg, _agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 0
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped
    device = raw.device
    n = raw.num_envs

    shuttle_pos = torch.tensor([[0.0, 0.0, 1.5]], device=device)
    raw._shuttle = SimpleNamespace(data=SimpleNamespace(root_pos_w=shuttle_pos))
    contacts = (FakeContact(n, device), FakeContact(n, device))
    raw._contacts = contacts

    def reset_state():
        raw.rally_resolved[:] = False
        raw.rally_just_resolved[:] = False
        raw.last_hitter[:] = -1
        raw.next_hitter[:] = 0
        raw.just_hit[:] = False
        raw.hit_count[:] = 0
        raw.serve_height_fault[:] = False
        raw.double_hit_fault[:] = False
        raw.net_fault[:] = False
        raw.out_fault[:] = False
        raw.shuttle_landed[:] = False
        raw.rally_winner[:] = -1
        raw.rally_loser[:] = -1
        raw._in_contact[:] = False
        raw.outgoing_eval_step[:] = -1
        raw._sub_prev_pos[:] = 0.0
        raw._sub_curr_pos[:] = 0.0
        for contact in contacts:
            contact.set_force(0.0)

    checks = Checks(env)

    # 1. Serve above 1.15 m is a fault won by the receiver.
    reset_state()
    shuttle_pos[0, 2] = 1.5
    contacts[0].set_force(10.0)
    raw._update_hits()
    checks.check(
        "high serve faults the hitter",
        bool(raw.serve_height_fault[0])
        and bool(raw.rally_resolved[0])
        and int(raw.rally_winner[0]) == 1
        and not bool(raw.just_hit[0, 0]),
        detail=f"flag={raw.serve_height_fault.tolist()} winner={raw.rally_winner.tolist()}",
    )

    # 2. A legal serve below 1.15 m registers one hit and passes the turn.
    reset_state()
    shuttle_pos[0, 2] = 0.9
    contacts[0].set_force(10.0)
    raw._update_hits()
    checks.check(
        "legal serve registers a hit",
        bool(raw.just_hit[0, 0])
        and int(raw.last_hitter[0]) == 0
        and int(raw.next_hitter[0]) == 1
        and not bool(raw.rally_resolved[0]),
        detail=f"hit={raw.just_hit.tolist()} last={raw.last_hitter.tolist()} next={raw.next_hitter.tolist()}",
    )

    # 3. Sustained contact does not count twice.
    raw._update_hits()
    checks.check(
        "sustained contact counts once",
        int(raw.hit_count[0, 0]) == 1 and not bool(raw.double_hit_fault[0]),
        detail=f"hits={raw.hit_count.tolist()} double={raw.double_hit_fault.tolist()}",
    )

    # 4. A second, separated contact out of turn is a double-hit fault.
    contacts[0].set_force(0.0)
    raw._update_hits()
    contacts[0].set_force(10.0)
    raw._update_hits()
    checks.check(
        "out-of-turn contact faults the hitter",
        bool(raw.double_hit_fault[0])
        and bool(raw.rally_resolved[0])
        and int(raw.rally_winner[0]) == 1,
        detail=f"double={raw.double_hit_fault.tolist()} winner={raw.rally_winner.tolist()}",
    )

    # 5. Landing on player 1's half gives the point to player 0.
    reset_state()
    raw.last_hitter[:] = 0
    raw.shuttle_landed[:] = True
    raw._sub_prev_pos[0] = torch.tensor([1.0, 0.0, 0.10], device=device)
    raw._sub_curr_pos[0] = torch.tensor([1.0, 0.0, 0.02], device=device)
    raw._update_rally_result()
    checks.check(
        "landing winner follows the half",
        bool(raw.rally_resolved[0]) and int(raw.rally_winner[0]) == 0,
        detail=f"resolved={raw.rally_resolved.tolist()} winner={raw.rally_winner.tolist()}",
    )

    # 6. Crossing the net below the tape faults the last hitter.
    reset_state()
    raw.last_hitter[:] = 0
    raw._sub_prev_pos[0] = torch.tensor([-0.5, 0.0, 0.5], device=device)
    raw._sub_curr_pos[0] = torch.tensor([0.5, 0.0, 0.5], device=device)
    raw._update_rally_result()
    checks.check(
        "net fault faults the hitter",
        bool(raw.net_fault[0]) and int(raw.rally_winner[0]) == 1,
        detail=f"net={raw.net_fault.tolist()} winner={raw.rally_winner.tolist()}",
    )

    # 7. Leaving the singles sideline faults the last hitter.
    reset_state()
    raw.last_hitter[:] = 1
    raw._sub_prev_pos[0] = torch.tensor([1.0, 2.0, 0.5], device=device)
    raw._sub_curr_pos[0] = torch.tensor([1.0, 3.0, 0.5], device=device)
    raw._update_rally_result()
    checks.check(
        "out of bounds faults the hitter",
        bool(raw.out_fault[0]) and int(raw.rally_winner[0]) == 0,
        detail=f"out={raw.out_fault.tolist()} winner={raw.rally_winner.tolist()}",
    )

    env.close()
    if checks.failures:
        raise SystemExit(f"{len(checks.failures)} rule checks failed: {checks.failures}")
    print("ALL RULE CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
