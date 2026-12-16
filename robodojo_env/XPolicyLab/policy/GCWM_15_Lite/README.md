# GCWM_15_Lite

Lite v124 在 v123 的单模型规划基础上增加同轮条件执行提示，共享 [GCWM_15](../GCWM_15/) 的执行层和图谱。选择 `GCWM_15_Lite` 启动，保留同一提交的两个相邻目录。模式按每局实例设置。原入口保持原行为。

## 决策与执行

- 主模型通过 `verify.check` 或 `plan.mark` 确认目标，决定是否 `give_up`。没有独立验收、执行纠错、放弃审批模型或实验派发审计。首次运动仍需登记物体和目标。未完成目标会阻止 `finish`，放弃仍需实际归位。
- 入位且几何一致时可原地闭爪。普通原地松爪由主模型判断支撑。已完成当帧全部配对测量的插入省去重复接触标记。保留矛盾、失稳、精细放置、碰撞和关节限制等检查。
- 主模型可能误判姿态、支撑和最终状态。自评记录使用 `policy_self_check`，只能证明主模型做出了判断。

## 同轮条件执行

主模型可以在一次 Python 调用里预检、选择并执行。预检本身不派发运动。对夹距不变、无需接触且可互换的动作，先按偏好排序。逐个调用 `preview_both` 时，首个符合目标条件且 `feasible` 与 `predicted_reached` 均为真的动作即可执行，结束搜索。

`preview_routes` 会检查整批路线。`selected_index` 为首条通过路线的下标，0 有效，全部失败时为 `None`。`next_move` 只给该路线的第一段。后续每段都看刚执行完的实际回包 `r`，只有 `r.reached and not (r.blocked or r.truncated)` 且夹持稳定时才继续。计划接触、改变夹距、发生滑移或需要新图时，先结束这段连续动作。

例如可以把两段空手接近放在同一轮，在接触前请求腕图。试提后看新图确认物体跟随，松爪后检查支撑稳定再撤离。精细配合、换手和布局选择仍按各自的操作条件判断。

## 里程碑与技能

沿用 v123 的规划引导，提前分配双臂任务，必要时改变支撑或位置，按物体进展和新增证据决定是否切换方案。独立动作在两手任意一侧先完成都安全时可以合并。路径冲突时可缩短其中一段或分开执行。

里程碑描述可观察的任务结果。主模型可以在同一里程碑下切换或组合技能。两个手臂分别服务不同目标时，通过 `move_both(..., milestones=dict(left=left_id, right=right_id))` 记录归属。

- Slide、Grasp、Pick、Carry、Place 使用移动和夹爪命令组合完成。
- Hold、Transfer、Insert、Home 分别调用 `robo.hold`、`robo.transfer`、`robo.insert`、`robo.home`。

## 配置和复核

模型优先取 [deploy.yml](deploy.yml) 的 `model`，其次取 `GCWM_MODEL`，缺省使用 `gpt-6-sol`。网关与 SAM3 沿用 GCWM_15 的启动配置。启动脚本读取 Lite 目录下的可选 `.env` 或原版配置。勿提交凭据。

固定提示见 [lite_prompt.py](../GCWM_15/GCWM/src/GCWM/lite_prompt.py)。接口签名按运行时代码生成，每个方法和属性的用途通过 `API_COMMENTS` 维护。查看离线组装结果时可在 GCWM_15/GCWM 目录使用已安装依赖的 Python 运行下列命令。

```bash
PYTHONPATH=src python -c 'from GCWM.play import build_prompt_parts; from GCWM.prompt import TaskCard; print(build_prompt_parts(TaskCard("arx_x5","example",0,"",[]), lite_mode=True, images="on-sim-step", feedback="pure")[0])'
PYTHONPATH=src python -m pytest -q tests/test_lite_prompt.py tests/test_lite_review.py tests/test_lite_motion.py
```

实际首轮消息由固定提示、任务卡、开场图及可用的示范组成。工具定义单独发送。每局的 `prompt.txt` 可用来核对该局文本。
