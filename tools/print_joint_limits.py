from pathlib import Path
import sys
ROOT=Path(r"D:/badminton/BadmintonLab-Game"); sys.path.insert(0,str(ROOT/"scripts"/"rsl_rl"))
from isaaclab.app import AppLauncher
import argparse
p=argparse.ArgumentParser(); p.add_argument("--num_envs",type=int,default=1); AppLauncher.add_app_launcher_args(p)
a,h=p.parse_known_args(); sys.argv=[sys.argv[0]]+h
app=AppLauncher(a); sim=app.app
import gymnasium as gym, torch
from isaaclab_tasks.utils.hydra import hydra_task_config
import badmintonlab_game.tasks
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage
@hydra_task_config("BadmintonLab-Game","rsl_rl_cfg_entry_point")
def main(cfg,_):
    apply_stage(cfg,"serve_rally"); cfg.scene.num_envs=1; cfg.seed=0
    env=gym.make("BadmintonLab-Game",cfg=cfg); env.reset(); raw=env.unwrapped
    robot=raw.scene["robot_0"]; lim=robot.data.joint_limits[0].cpu()
    for i,n in enumerate(robot.joint_names):
        print(f"{i:2d} {n:28s} [{lim[i,0]:+.3f}, {lim[i,1]:+.3f}]")
    env.close()
main(); sim.close()
