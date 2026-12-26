# 摆杆与钢球运动控制仿真

用 Python 模拟钢球在摆杆上的运动，比较 PID、LQI、ADRC 和 DQN 在定点、折返和阶跃任务中的表现。模型考虑了滚动摩擦、机构振动、相机延迟和车体加速度。

[交互面板](examples/interactive_panel.html) · [24 组实验数据](examples/summary.csv) · [测试记录](https://github.com/GGbond-studying/ball-beam-control-sim/actions) · [配套实车](https://github.com/GGbond-studying/k230-stm32-ball-balancer)

![LQI 折返仿真](docs/images/lqi-tracking.gif)

图中底盘静止，LQI 控制钢球从中心滚到 +5 cm，回到中心后再滚到 −5 cm。下载 [interactive_panel.html](examples/interactive_panel.html) 后用浏览器打开，可拖动目标位置，切换 PID、LQI 和 ADRC。

## 加速度前馈对比

两组仿真各运行 30 秒，目标都在槽中央，LQI 参数和车体运动轨迹相同。加入模拟 IMU 前馈后，球位最大偏差从 12.927 cm 降至 0.693 cm。

| 加速度前馈 | 全程最大偏差 | 巡航段最大偏差 | 绝对误差积分 |
| --- | ---: | ---: | ---: |
| 关闭 | 12.927 cm | 6.693 cm | 1.84281 m·s |
| 开启 | 0.693 cm | 0.445 cm | 0.07068 m·s |

[原始数据](examples/vehicle_compare.csv)以米记录位置。巡航段取测得加速度绝对值小于 0.15 m/s² 的样本。模型允许球位超出槽端，因此无法从这些数值判断实车是否脱轨。实车用轮速估计加速度。

<details>
<summary>球位、摆杆角度、控制量与车体扰动曲线</summary>

![开启前馈后的仿真曲线](docs/images/vehicle-timeseries.png)

</details>

## 运行

以下命令适用于 Ubuntu 和 Python 3.12。运行 JavaScript 与 Python 的数值一致性测试还需要 Node.js。

```bash
git clone https://github.com/GGbond-studying/ball-beam-control-sim.git
cd ball-beam-control-sim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q
python run_sim.py
```

默认运行 LQI 控制的 +7 cm 阶跃，动画保存到 `results/task3_animation.gif`。要复现页首的折返动画，将 [ballbeam/config.py](ballbeam/config.py) 中的 `TASK` 改为 `"TASK2"`，其余参数保持默认。无桌面环境可先执行 `export MPLBACKEND=Agg`。

| 命令 | 输出 |
| --- | --- |
| `python run_sim.py` | 单次实验误差和动画 |
| `python run_all.py` | 控制器对比报告、曲线、数据和交互面板 |
| `python run_matrix.py --workers 2` | 4 个控制器 × 3 项任务 × 2 种工况的动画和汇总表 |
| `python -m ballbeam.viz.interactive` | 离线交互面板 |
| `python seed_sweep.py` | 多个随机种子下的误差对比 |

## 参数与数据

[动力学参数](ballbeam/model/params.py) · [仿真主循环](ballbeam/sim/runner.py) · [PID](ballbeam/control/pid.py) · [LQI](ballbeam/control/lqr.py) · [ADRC](ballbeam/control/adrc.py) · [DQN](ballbeam/control/dqn.py)

- `TASK1` 保持在中心，`TASK2` 做 ±5 cm 折返，`TASK3` 跟踪 +7 cm 阶跃。[run_all.py](run_all.py) 会把[折返实验](ballbeam/scenarios/task3_seq.py)的动画也写入 `results/task3_animation.gif`，覆盖默认阶跃动画。
- `DISTURBANCE_MODE` 可选静止底盘 `off`、车辆加减速 `car` 或恒定扰动 `const`。批量实验只跑前两种。
- [汇总表](examples/summary.csv)中，`max_e` 是最大绝对误差，`end_e` 是最后 20% 样本的平均绝对误差，单位均为 cm。部分 DQN 工况发散，表中保留原始结果。`skipped` 表示复用了已有动画。
