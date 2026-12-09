# BadmintonLab-Game

Booster T1 羽毛球机器人共享策略自对弈训练，基于 Isaac Lab 和 RSL-RL PPO。

## 安装
环境要求：

**务必使用 Isaac Lab 2.3.2 和 Isaac Sim 5.1.0。**

- Python 3.11
- Isaac Lab 2.3.2
- Isaac Sim 5.1.0
- PyTorch 2.7

```bash
python -m pip install -e source/badmintonlab_game
```

## 训练

```bash
python scripts/rsl_rl/train.py --headless
```

默认任务为 `BadmintonLab-Game`。可以先用较少球场进行冒烟检查：

```bash
python scripts/rsl_rl/train.py --headless --num_envs 4 --max_iterations 2
```

## 权重与结果

`hit_move_v2` 是当前版本：一块场地上两个 T1 共享同一策略真实对打，按 9 关球型课程逐级放宽（warmup → slow_wide → depth_front → depth_back → width → net → drive → smash → mixed），另有第 10 关规则发球。训练在 4096 块并行球场、约 16.7 s/迭代下进行到 5200 次迭代。

| 文件 | 说明 |
| --- | --- |
| `weights/model_5200.pt` | 最终 RSL-RL checkpoint，课程第 3 关（depth_back），5200 次迭代 |
| `weights/player_policy_5200.pt` | 由 `model_5200.pt` 导出的 TorchScript actor，输入 124 维原始观测、输出 23 维关节目标，观测归一化已冻结 |
| `weights/model_4550_seed.pt` | v2 课程种子模型；level 0 确定性评估：接触 79.5%、有效回球 78.2%、过网 78.9%、摔倒 1.19%（1093 次接球机会） |

`model_5200` 在 level 3 最近窗口的指标（双方）：

- 整体回球 78.7% / 78.8%，摔倒 11.1% / 10.8%；
- drop：回球 72.0%、摔倒 9.4%；
- deep_clear：回球 73.6%、摔倒 89–96%。这是当前主要短板——深高远球落点在 −6.4~−5.2 m，接球方需后退 1.55–2.6 m，超出约 1.2 m/s 的步速；
- 3 万回合升级窗口：return 0.765（门槛 0.73）、fall 0.354（门槛 0.10），因此卡在 level 3，训练在 5200 次迭代停止。

训练配置、课程状态与 TensorBoard 记录见 `results/hit_move_v2_5200/`；评测结果 JSON、球型目录与演示视频在 `artifacts/`（视频：`artifacts/hit_move_1250_20rallies.mp4`）。

评测最终模型：

```bash
python tools/eval_hit_move.py --checkpoint weights/model_5200.pt \
    --num_envs 32 --opportunities 1024 --output artifacts/model_5200_eval.json
```

加载 TorchScript 策略（评测接口为原始观测，无需再做归一化）：

```python
import torch

policy = torch.jit.load("weights/player_policy_5200.pt")
actions = policy(observations)  # observations: (N, 124)
```
