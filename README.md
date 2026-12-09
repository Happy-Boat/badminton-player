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

## 8 小时训练

`planned_receive` 是默认的接球训练，`planned_match` 是面向课程评测的对战训练。
两者都用 1 kHz 物理和 50 Hz 神经网络策略。规划器用当前球速和机器人状态，
在多个击球时刻和正面、侧身站位中选择运动可达的目标。课程从易球和部分辅助站位开始，
逐步缩减辅助，最后加入无辅助的混合喂球。`planned_match` 还会增加课程规则发球，
最后一级只用规则发球开局。训练和提交配置使用彼此镜像的靠近发球击球点的准备站位，球仍由课程环境放置。

    python scripts/rsl_rl/train.py --headless --stage planned_match --planned-rewards dense \
        --accelerated --fast-training --num_envs 1024 --seed 42 \
        --time-budget-hours 8 --run_name dense_8h

如果持有旧的原生 `model_5200.pt`，在该命令上加
`--warm-start /path/to/model_5200.pt --reset-noise --noise-std 0.18`。热启动保留原有
actor 和 critic 的初始输出，新增的八维特征从零权重开始参与学习。训练时钟涵盖进程启动，
预算到点后停止新的仿真步和更新，保存最近一次完成的更新。先用 `--num_envs 4 --max_iterations 2`
做冒烟测试，再依据实际训练吞吐量选择并行场地数。历史 checkpoint 和日志未包含在这个 Git 快照中。

### 奖励与对手训练

`planned_receive` 和 `planned_match` 的训练入口默认用 `dense` 奖励。接球专项在首次有效回球后
重开，接球方摔倒也会结束接球专项。加速模式的发球和回球专项分别在开局目标被确认后重开。
普通对局的得分奖励为胜方 +24、负方 −24，训练超时记为平局。专项只给完成目标的球员一次
+12。开局被判为可达且最终失败时，该专项球员扣 1.8。过网后出界没有开局分。
每方每回合第一次摔倒扣 3，并保留小幅关节越限、动作突变、脚滑及球拍撑地罚项。
课程 `play` 的判分、发球、物理和策略导出接口保持原样。

跑位、挥拍和回位用势函数差分 `gamma * Phi(next) - Phi(previous)` 引导。接球势函数考虑
剩余时间、姿态、可达余量和球拍到击球点的距离，低球和发球鼓励向上送拍，高球允许平击和下压。
新奖励在触球后的首个控制步根据实测出球速度预测过网高度、出界和落点安全余量。
出球质量进入原有势值，触球前的准备势值按 0.20 秒时间常数逐渐衰减，让机器人转入回位。
终止状态的势值为零，`gamma` 从 PPO 读取。反复跑进跑出或等待目标刷新不会积累折扣后的额外收益。
有站位辅助的球继续提供训练样本。晋级和练习采样的能力估计使用随机分配的无辅助样本，
主课程从 2048 个无辅助回合开始检查样本量。每个必练球型和单独设有门槛的发球都累计到
至少 128 次后才判定晋级，样本较少的球型可以跨过总回合数门槛继续累计。

从零开始可先跑 `planned_receive --accelerated`，再用习得接球的 checkpoint 热启动
`planned_match --accelerated`。已有能稳定回球的策略可直接进入对战训练。
用 `--planned-rewards outcome` 可复现上一版的跑位、挥拍和回位塑形。
`legacy` 对应更早的奖励权重、晋级窗口和辅助统计口径。

对已有的多个策略，可用导出的 TorchScript 建立固定对手池。每场对局随机选一个对手，
正式对局的学习方随机换边，专项练习把发球或接球任务分给学习方。
每个场地只把学习方的动作和回报交给 PPO。支持 132 维的新策略和本项目 124 维的旧策略。

    python scripts/rsl_rl/train.py --headless --stage planned_match --accelerated \
        --warm-start /path/to/receiver_checkpoint.pt \
        --opponent-pool /path/to/player_A.pt /path/to/player_B.pt \
        --num_envs 1024 --seed 42 --time-budget-hours 24

差分奖励参考了 [Ng 等人的势函数奖励塑形](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)
和 [Grześ 对终止势值的处理](https://aamas.csc.liv.ac.uk/Proceedings/aamas2017/pdfs/p565.pdf)。
接球、挥拍和对战分开练习的设计参考了 [人形羽毛球分阶段训练](https://arxiv.org/abs/2511.11218)
与 [多智能体竞争训练](https://arxiv.org/abs/1710.03748)。

### 独立训练发球和回合策略

课程 `play` 接收 `player_cfg.py` 和一个 TorchScript 模型。可将两个独立策略封装在同一个模型文件里。
用 132 维 `--planned` 配置提交，文件内部按各球场的未归一化观测分派。轮到自己且首拍还未击出时调用
发球模型。对手发球前、本方发球完成后及后续回合调用回合模型。两套权重和观测归一化各自保留。

先从现有的原生 checkpoint 或 TorchScript 封装基线：

    python scripts/rsl_rl/export_split_policy.py --serve serve_model.pt --rally receive_model.pt --output initial_pair.pt

用原生权重分别热启动，同一个基线对手池也可以替换成多个 TorchScript 对手：

    python scripts/rsl_rl/train.py --headless --stage planned_match --specialist serve \
        --warm-start serve_model.pt --partner-policy initial_pair.pt --opponent-pool initial_pair.pt \
        --fast-training --num_envs 1024 --seed 42 --time-budget-hours 4

    python scripts/rsl_rl/train.py --headless --stage planned_match --specialist rally \
        --warm-start receive_model.pt --partner-policy initial_pair.pt --opponent-pool initial_pair.pt \
        --fast-training --num_envs 1024 --seed 42 --time-budget-hours 4

两次训练都用课程发球开局并打完整回合。另一阶段由冻结搭档接管，PPO 的动作策略更新只对应
学习策略实际负责的阶段，价值网络覆盖完整回合。发球专项每回合负责发球，已确认合规的发球额外记 6 点
训练奖励。回合专项会抽样发球方和接发方。最终以固定对手下的胜率筛选组合。

    python scripts/rsl_rl/export_split_policy.py --serve improved_serve.pt --rally improved_rally.pt --output submission/player.pt
    python tools/gen_player_cfg.py --planned --output-dir submission

导出原生 124 维策略时默认保留其旧观测，原生 132 维策略默认使用抗对手观测预处理。若专项训练用了
`--full-opponent-observations`，导出相应原生权重时用 `--serve-observations full` 或
`--rally-observations full`。已导出的 TorchScript 沿用其内置预处理。

### 复用旧发球和接球权重

`--warm-start` 接受本项目 124 维或 132 维的原生 RSL-RL MLP checkpoint，加载 actor
和观测归一化，并新建优化器。critic 输入兼容时也一起加载。124 维权重的八个规划输入从零权重开始。
已有接球机能力时可用它作底座，再把发球和接球专家同时传给训练入口。

    python scripts/rsl_rl/train.py --headless --stage planned_match \
        --accelerated --fast-training --warm-start /path/to/receive_model.pt \
        --serve-teacher /path/to/serve_model.pt --receive-teacher /path/to/receive_model.pt \
        --num_envs 1024 --seed 42 --time-budget-hours 8 --run_name opening_transfer

两位老师都接受 124 或 132 维原生 MLP 或 TorchScript。TorchScript 只有导出策略时可省略
`--warm-start`，用两位老师监督初始化后的学生。旧原生 MLP 需沿用其训练时的激活函数配置。
老师只在各自熟悉的开局阶段提供动作标签。学生负责仿真里的每一步动作，PPO 更新后才加入模仿更新，
且学生继续使用抗对手姿态干扰的输入。默认老师权重在本次训练的前 300 次 PPO 更新中逐渐降到零，
可用 `--teacher-updates` 调整。方法参考 [Policy Distillation](https://arxiv.org/abs/1511.06295)
和 [DAgger 对学生策略所访问状态的标注](https://proceedings.mlr.press/v15/ross11a.html)。

`tools/report_training.py` 显示老师样本数和模仿损失，还分开报告完整对局的合法发球率、接到发球的比例
和把合法发球回过去的比例。球机回球率用于衡量专项能力，完整对局的接发指标用于衡量迁移。

### 加速训练

`--accelerated` 在每次重置时将 30% 的开局分配给短练习。从第一轮就接触高远球、吊球、
网前球、平抽和杀球。`planned_match` 的短练习中也包含官方发球。完成一次有效回球或发球后，
练习立即重置，常规对局仍按原规则继续。采样优先练成功率居中的球型，每类球都有保底份额，
掌握得越好就越少使用接球站位辅助。主课程只根据自身档位的回球、发球和摔倒统计晋级。
在 `dense` 下，合格的辅助接球有 55% 的概率直接从同一条来球轨迹的后段开始，剩余击球时间
约 0.25、0.40 或 0.55 秒。缩短来球都标为辅助样本。

两个球员共用一次球路积分，观测仍按各自坐标系计算。发球机启动时把所有合格球汇入同一个池，
并复用固定阻力下的落点预测。接触和判分仍在每个物理子步执行，常见路径使用固定形状的张量
掩码，以减少 CPU 等待 GPU 的次数。此次改动保留 1 kHz 物理和 50 Hz 控制默认值。
`--fast-training` 用 Triton 将每批轨迹的完整积分融合为一次 CUDA 调用，并略过逐子步击球几何诊断。
成功启用时日志会显示 `Fused CUDA trajectory integration active`。Triton 不可用时自动用 PyTorch 积分。

以下命令分别测轨迹积分耗时和训练吞吐量。训练报告还显示无辅助有效回球率、可达来球的触球率和触球后的有效回球率。

    python tools/benchmark_flight.py --batch 1024
    python tools/report_training.py --run logs/rsl_rl/planned_match/运行目录

吞吐量用同一块 GPU、起始权重、种子及场地数比较带与不带 `--fast-training` 的 `Perf/total_fps`。
学习速度用 `outcome` 作基线，比较达到同一个无辅助有效回球率目标所需的样本数和墙钟时间。
用下面的 `eval_hit_move.py --level 3` 测无站位辅助的各球型回球率，用课程 `play` 对固定对手比较 8 小时后的胜率。
开局练习参考了根据当前能力分配样本的思路。采样指标用本项目的有效回球率。
[Prioritized Level Replay](https://proceedings.mlr.press/v139/jiang21b.html) ·
[分阶段人形羽毛球](https://arxiv.org/abs/2511.11218)

### 对手姿态鲁棒性

规划阶段默认把策略输入中的对手朝向和位置固定在同一个参考站姿。有效击球目标由来球与本方状态计算，
等球和回位时使用本方半场中心。训练价值网络和对手池里的旧策略仍可读原始观测。
球机开局的对手站位和朝向独立抽样，打破旧训练里双方镜像站位的相关性。正式发球保持课程站位。

现有 132 维原生权重可以继续用 `--warm-start` 训练。导出 132 维 TorchScript 时默认启用相同的输入
处理，因此可以直接导出一份用于评估。旧权重在屏蔽对手线索后的回球率需要重新验证。
124 维旧权重可用 `--opponent-invariant` 导出。需要复现旧输入时，训练、回放、接球评测和导出
都支持 `--full-opponent-observations`。

    python tools/eval_hit_move.py --stage planned_receive --level 3 \
        --checkpoint /path/to/model.pt --seed 42 --opportunities 2048 \
        --vary-opponent-stance --output artifacts/opponent_stance_eval.json

加 `--full-opponent-observations` 可以用同一权重、同一站位扰动分布跑旧输入基线。
比较各球型的无辅助触球率、有效回球率和摔倒率。

### 诊断和测量

旧默认入口是固定抛球的 `selfplay`。历史 `hit_move` 深高远球的主要失败是来球与站位的
配对超出了旧步态，固定 1.6 m 截面也漏掉了压低的球。旧的 50 ms 显式积分在高速段还有
较大的水平漂移。新判据按合法接回球和逐球型摔倒率升课。击球后的回位、出球压力和实际得分
分别进入训练信号，跨网后出界的球不会被当成已完成回球。

    python tools/validate_interception.py --samples 1024
    python -m pytest -q tests/test_interception.py

    python tools/eval_hit_move.py --stage planned_receive --level 3 \
        --checkpoint /path/to/model.pt --seed 42 --opportunities 2048 \
        --output artifacts/planned_receive_seed42.json

用相同的场地、档位和种子测试旧权重时加 `--legacy-checkpoint`。对比 JSON 的 `per_shot`
中的有效回球及摔倒率，尤其关注 `deep_clear`、`net`、`drive` 和 `smash`。离线飞行测试用同一
批球和 1 ms 数值积分作参考，每球型抽样 1024 次。深高远球的飞行位置 P90 误差从
3.52 m 降到 0.067 m。在假设 1.55 m/s 步速、3.0 m/s² 加速度和中场起步时，新规划器
估计只有 34.6% 的这类球有可达击球点。这些数字是模型诊断，接球率由 Isaac Sim 对局评估。

### 课程提交和官方对战

以 [课程 play 分支](https://github.com/ailab-pku/BadmintonLab-Game/tree/play) 的规则和代码为准。
开局由随机一方击打静止下落的球，击球高度上限 1.15 m。落地、出界、下网及违例由官方环境
判分。摔倒本身不判负，官方比赛无回合计时上限。训练对局保留 30 秒 PPO 回合上限。

    python tools/gen_player_cfg.py --planned --output-dir submission
    python scripts/rsl_rl/export_torchscript.py --checkpoint /path/to/model.pt \
        --output submission/player.pt

提交 `submission/player_cfg.py` 和 `submission/player.pt`。规划目标只作为自定义观测，
关节动作由神经网络输出。新策略有 132 维输入和 23 维动作，冻结的归一化由导出的模型执行。
`submission/player1_cfg.py` 用于本地镜像测试。

在本仓库运行下面的同步命令，将候选策略配置接入独立的课程 `play` checkout。与对手各自使用
匹配各自策略的配置。与原 124 维旧策略对战时，可对旧策略一侧运行默认模式的同步命令。

    python tools/sync_play_cfg.py --planned --side 0 --play-root /path/to/course-play

切换到课程 checkout 且激活其 Python 环境后，用课程脚本比较实力。用多个种子、交换场地两侧，
并对固定对手汇总正式判分。镜像自对弈用于测流程，对战强度以固定对手对局为准。

    python scripts/rsl_rl/play.py --headless --num_envs 32 --num_rallies 100 --seed 42 \
        --player0_checkpoint /path/to/submission/player.pt \
        --player1_checkpoint /path/to/opponent.pt

方法参考 [ETH 的羽毛球轨迹预测与全身控制](https://doi.org/10.1126/scirobotics.adu3922)、
[分阶段人形羽毛球训练](https://arxiv.org/abs/2511.11218) 和
[DeepMind 的竞赛机器人技能分解](https://arxiv.org/abs/2408.03906)。


## 历史基线与结果

`hit_move_v2` 是历史基线：一块场地上两个 T1 共享同一策略真实对打，按 9 关球型课程逐级放宽（warmup → slow_wide → depth_front → depth_back → width → net → drive → smash → mixed），另有第 10 关规则发球。训练在 4096 块并行球场、约 16.7 s/迭代下进行到 5200 次迭代。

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

原训练环境的配置、课程状态与 TensorBoard 记录见 `results/hit_move_v2_5200/`；评测结果 JSON、球型目录与演示视频在 `artifacts/`（视频：`artifacts/hit_move_1250_20rallies.mp4`）。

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
