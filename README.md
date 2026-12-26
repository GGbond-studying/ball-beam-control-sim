# 摆杆与钢球运动控制仿真

小车突然刹车时，怎样让钢球留在槽中央？这个 Python 项目把钢球、摆杆、电机、相机延迟和车体加速度放入同一个仿真环境，用同一套任务比较控制策略。

[交互面板](examples/interactive_panel.html) · [24 组实验数据](examples/summary.csv) · [运行测试](https://github.com/GGbond-studying/ball-beam-control-sim/actions) · [配套实物项目](https://github.com/GGbond-studying/k230-stm32-ball-balancer)

![LQI 控制下钢球在正负五厘米目标之间折返的仿真动画](docs/images/lqi-tracking.gif)

*LQI 控制器，静止底盘。目标位置从中心切换到 +5 cm，回到中心后再切换到 −5 cm。动画来自既有仿真实验。*

## 先看一次实验

从 GitHub 下载 [interactive_panel.html](examples/interactive_panel.html)，用浏览器打开即可离线交互。可以切换 PID、LQI 和 ADRC，拖动目标位置并观察球位与摆杆角度的变化。面板提供简化的交互演示，批量实验由 Python 运行。

在一组 30 秒的整车运动仿真中，控制器都采用 LQI，目标均为保持在轨道中心。加入模拟 IMU 的加速度前馈后，起步和刹车时的偏移明显减小。

| 仿真设置 | 全程最大绝对误差 | 近似巡航段最大绝对误差 | 绝对误差积分 |
| --- | ---: | ---: | ---: |
| 无加速度前馈 | 12.927 cm | 6.693 cm | 1.84281 m·s |
| 加入模拟 IMU 前馈 | 0.693 cm | 0.445 cm | 0.07068 m·s |

[原始数据](examples/vehicle_compare.csv)中的位置单位为米。近似巡航段按测得加速度绝对值小于 0.15 m/s² 筛选。这里展示的是一次数值实验，模型允许数值位置越出槽体，不能据此判断实物的脱轨行为或定位精度。

<details>
<summary>查看加入前馈后的球位、摆杆角度和加速度曲线</summary>

![从上到下为钢球位置、摆杆角度、控制量和车体扰动](docs/images/vehicle-timeseries.png)

</details>

## 本地运行

建议使用 Python 3.12。以下命令适用于 Ubuntu。系统需要提供 Python 的 venv 模块，JavaScript 与 Python 数值一致性测试另需 Node.js。

```bash
git clone https://github.com/GGbond-studying/ball-beam-control-sim.git
cd ball-beam-control-sim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q
python run_sim.py
```

默认入口使用 LQI，在静止底盘上跟踪 +7 cm 阶跃。运行后查看终端误差和 `results/task3_animation.gif`。无桌面环境可先执行 `export MPLBACKEND=Agg`。

| 想做的实验 | 命令 |
| --- | --- |
| 单次测试，修改[配置](ballbeam/config.py)后运行 | `python run_sim.py` |
| 绘制曲线并导出报告、对比数据和交互面板 | `python run_all.py` |
| 批量运行 4 个控制器 × 3 项任务 × 2 种底盘工况 | `python run_matrix.py --workers 2` |
| 只生成浏览器交互面板 | `python -m ballbeam.viz.interactive` |
| 检查不同随机种子对实验的影响 | `python seed_sweep.py` |

## 如何读配置和数据

- **任务**　在 `run_sim.py` 和 `run_matrix.py` 中，`TASK1` 保持在中心，`TASK2` 做 ±5 cm 折返，`TASK3` 跟踪 +7 cm 阶跃。早期 [run_all.py](run_all.py) 中名称带 `task3` 的基准实验使用 [±5 cm 折返序列](ballbeam/scenarios/task3_seq.py)。两种入口都会写入同名动画，保留结果时请分开存放。
- **控制器**　[PID](ballbeam/control/pid.py)、[LQI](ballbeam/control/lqr.py) 和 [ADRC](ballbeam/control/adrc.py) 是三组模型控制对照。[DQN](ballbeam/control/dqn.py) 是研究基线，部分工况发散。矩阵保留了这些原始数值。
- **扰动**　`off` 关闭车体加速度，`car` 施加车辆加减速，`const` 引入恒定扰动。单次运行支持三种模式，批量矩阵只覆盖前两种。
- **误差**　[矩阵摘要](examples/summary.csv)中 `max_e` 为最大绝对误差，`end_e` 为最后 20% 样本的平均绝对误差，单位均为 cm。`gif` 记录批量生成时的相对文件名，本仓库只附一段代表性动画。`skipped` 表示复用了已有动画文件。
- **复现**　[动力学参数](ballbeam/model/params.py)包括槽长、球质量、摩擦和振动。[仿真循环](ballbeam/sim/runner.py)连接传感器、控制器与执行机构。归档的 CSV 和演示图保存在 `examples/` 与 `docs/images/`，新生成的结果写入 `results/`。

实物项目使用 K230、STM32 和轮速估计。这里的模拟 IMU、理想化机构和各控制器用于独立实验，仿真参数不能直接作为实机整定值。
