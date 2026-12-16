# GCWM_15_Lite

Lite v123 为单模型规划提示版本，共享 GCWM_15 v122 的执行层与图谱。选择 `GCWM_15_Lite` 启动，保留同一提交的相邻目录 [GCWM_15](../GCWM_15/)。模式按每局实例设置。原入口保持原行为。

## 决策与执行

- 主模型通过 `verify.check` 或 `plan.mark` 确认目标，决定是否 `give_up`。没有独立验收、执行纠错、放弃审批模型或实验派发审计。首次运动仍需登记物体和目标。未完成目标会阻止 `finish`，放弃仍需实际归位。
- 入位且几何一致时可原地闭爪。普通原地松爪由主模型判断支撑。已完成当帧全部配对测量的插入省去重复接触标记。保留矛盾、失稳、精细放置、碰撞和关节限制等检查。
- 主模型可能误判姿态、支撑和最终状态。自评记录使用 `policy_self_check`，只能证明主模型做出了判断。

## 里程碑与技能

v123 引导模型提前分配双臂任务、必要时改变支撑或位置、按物体进展和新增证据决定是否切换方案。独立动作在两手任意一侧先完成都安全时可以合并。路径冲突时可缩短其中一段或分开执行。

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
