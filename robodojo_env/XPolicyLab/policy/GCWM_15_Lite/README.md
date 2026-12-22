# GCWM_15_Lite

Lite v127 保留单模型规划，补充物体运动、支撑和松爪后的位置反馈。选择 `GCWM_15_Lite` 启动，保留同一提交的 [GCWM_15](../GCWM_15/) 与 Lite 两个相邻目录。两者共享内壁试移判断和腕图滑移监测，Lite 的自验和恢复流程按每局实例启用。

## v127 的落位预览

- 抓取前按物体最终姿态规划。单手完整路线可用 `robo.preview_transport(**plan, relative_to=dest, overlay=True)`，其中 `dest` 为已登记的目标保护盒。路点使用世界坐标。图谱跟踪相对落位，目标平移或偏航后提示重算，实际动作由模型决定。
- 预检提前失败时可补充关键点逆解误差。图中青色表示计划轮廓，橙色表示逆解估计，白色表示可选参照。图像仅供预判，接触、夹持和实际落位仍需观察。
- 观察腕同时看清工作端和交互目标。拉动前先找可夹持或勾住的受力点，并核对物体是否跟随。

12 月 17 日的 v125 修复更新了提示与回包。入位用 `entry_gap_mm`，搬运预检用 `held_span_mm`。布局按 `passing_shift_indices` 判断具体位移，0 只指原位。插入用 `total_depth_m`，更改方案后按 `recovery` 重新核对。原有参数名仍可用。当前动作到位、接触核验、试松稳定与本次目标验收分别看 `tcp_reached`、`contact_verified`、`seating_confirmed` 和 `verify.check` 返回的 `accepted`。最后一项表示计划已接受本次结果，物体的实际状态仍需观测。

## v126 的抓取与装配

- 当稳定夹持的深度不足时，预检可返回 `fingertip_trial`。只在接触点确实落在指端且扫掠有余量时考虑显式设置 `grasp["fingertip"] = True`，重新预检后核对双侧接触，短距离试提确认物体跟随。
- 图谱按物体和抓持周期保留夹距归零及该次入位信息，区分已发生掉件和没有对应证据的其他受阻目标。
- `robo.solve_moves` 支持用当前持物特征点和目标点求腕姿，按末端关节角核对各点偏差。双点接近可显式允许绕边转动和抬起一端。检查 `fit.edge_setup` 中的实际接近目标和原目标偏差，重新观察后再决定是否插入。详见[接口记录](../GCWM_15/API_CHANGELOG.md)。

## 决策与执行

- 主模型通过 `verify.check` 或 `plan.mark` 确认目标，决定是否 `give_up`。首次运动仍需登记物体和目标。未完成目标会阻止 `finish`，放弃仍需实际归位。
- 默认由主模型自验，保留本地数值检查。省略 `openai_options.lite_milestone_reviews` 或设为 `0` 均不会请求独立验收。需要对照时可在 [deploy.yml](deploy.yml) 将该项设为正整数，例如 `3` 表示每局最多 3 次。仅当关键目标首次提交完成且通过本地检查时触发，每个目标最多一次。独立验收依据近期 RGB、实际动作和测量，明确反证会退回完成声明。证据不足时保留主模型判断，并返回 `advisory`、`reason` 和 `next_check`。
- `preview_transport` 的入位或模拟闭爪受阻时，如当前双视角支持给定截面，Python 回包可提供 `grasp_candidates`。用 `p = robo.memory(name)['grasp_candidates'][0]` 读取，核对后调用 `robo.preview_transport(**p)`。通过模拟闭爪的候选仍可能受阻于搬运，实际抓稳程度还需试提观察。
- 如果回包还有 `conditional_route`，可用 `option = robo.memory(name)['transport_options'][0]` 查看完整备选路线。先核对 `option['requires']` 里的支撑面、落点和朝向是否符合任务，再用 `robo.preview_transport(**option['plan'])` 复检。只有明确允许自由落位时才采用平移或转向的候选。预检不执行动作，抓稳与松爪前的实际支撑仍需观察。
- 入位且几何一致时可原地闭爪。原地松爪由主模型判断支撑，包括精细配合后的释放。可选标点不足会返回 `uncertain`，实测滑移、支撑偏移、交接未就绪与碰撞仍会阻止继续张爪。
- 带图插入复用当前全部配对测量。推进到位后可以在同一轮继续，仍须判断物体是否入座。纠偏后须重新测量，无有效配对测量时推进仍需入口证据。
- 双持调姿保留载荷、关节限位、沿程绕转和碰撞检查。目标转角本身不会触发拒绝。
- 主模型可能误判姿态、支撑和最终状态。自评记录使用 `policy_self_check`，只能证明主模型做出了判断。

## 判断技能结果

- 读 `robo.memory` 中的 `outcome/<ID>/<effect>` 时核对观察步、对象和效果。三态 `confirmed`、`uncertain`、`contradicted` 只回答该项观察。可见轮廓稳定无法证明最终边距合格。
- 精细配合时，`contact_check` 的 `ready` 表示接触标记可用。另读 `seat`。原地小幅松爪前后可在同一固定视角标记可辨认的 `load`、`support` 特征。缺少实际关节反馈或画面依据时，支撑状态保持不确定。发现明显相对位移时先调整再复核。
- 对侧手持稳、接收手提供抓点并声明接触载荷时，普通预检可同时返回 `transfer_check`。检查接收位置误差与闭爪净空，`optional_pitch` 仅供选择。改用 `transfer` 时显式复用预检的 `path`，后续搬运和撤手可另用 `plan` 联合预检。
- 插入后，`insert_observation` 对比图像特征沿推进方向的实测位移和刚性夹持时的预计位移。明显滞后时可核对滑移与入座深度。机械臂到位不代表物体已入座。
- 开爪和撤手后，`release_change` 提供可见轮廓变化或匹配位置与预计位置的偏差。仅凭视觉变化不会暂停同轮后续运动。投影偏差不能直接证明翻倒。
- 对有数值间距的目标，优先使用撤手后当前目标下的 `approach_gap`。缺测、低质量或区间触边会在自验和图谱保留 `spacing_warning`，可接受主模型的显式判断。有效区间完全越界或相关载荷仍在手时拒绝完成。
- 实测抓持后夹距归零时，如果当前画面能同时看清空爪和已分离物体，可按回包提示用 `observe` 报告 `separate_from`。收到 `confirmed_empty` 后清除旧载荷并保护掉落物，检查原地开爪空间。仅清除载荷不会解除异常保护。

## 同轮条件执行

主模型可以在一次 Python 调用里预检、选择并执行。预检本身不派发运动。对夹距不变、无需接触且可互换的动作，先按偏好排序。逐个调用 `preview_both` 时，首个符合目标条件且 `feasible` 与 `predicted_reached` 均为真的动作即可执行，结束搜索。

`preview_routes` 会检查整批路线。`selected_index` 为首条通过路线的下标，0 有效，全部失败时为 `None`。`next_move` 只给该路线的第一段。后续每段都看刚执行完的实际回包 `r`，只有 `r.reached and not (r.blocked or r.truncated)` 且夹持稳定时才继续。计划接触、改变夹距、发生滑移或需要新图时，先结束这段连续动作。

例如可以把两段空手接近放在同一轮，在接触前请求腕图。试提后看新图确认物体跟随，松爪后检查支撑稳定再撤离。精细配合、换手和布局选择仍按各自的操作条件判断。

## 里程碑与技能

沿用 v123 的规划引导，提前分配双臂任务，必要时改变支撑或位置，按物体进展和新增证据决定是否切换方案。独立动作在两手任意一侧先完成都安全时可以合并。路径冲突时可缩短其中一段或分开执行。

里程碑描述可观察的任务结果。主模型可以在同一里程碑下切换或组合技能。两个手臂分别服务不同目标时，通过 `move_both(..., milestones=dict(left=left_id, right=right_id))` 记录归属。省略映射时优先选当前或唯一可确定的目标。提供映射时只记有效运动臂的未完成目标，其余留空。动作成功不会自动完成目标。

- Slide、Grasp、Pick、Carry、Place 使用移动和夹爪命令组合完成。
- Hold、Transfer、Insert、Home 分别调用 `robo.hold`、`robo.transfer`、`robo.insert`、`robo.home`。

## 配置和复核

当前工作区支持 `inspect.getsource(fn)` 查询本局定义的 Python 函数，含已归档轮次。视觉工具 `edges`、`contours` 最多返回 12 个候选，`inspect_views` 也接受 `roi` 指定裁剪框。

Lite v125 在首次规划和策略变化时，主模型可在现有 `python` 工具的 `code` 同级写入 `strategy_memory`。用两三句话概括当前目标、选定方案、已排除选项、疑点和下一步。有效写入会替换本局旧记忆，未变化时省略即可。该笔记属于主模型的计划，不能证明动作结果，也不会改变执行许可。

阶段重建时保留最近 9 轮主模型调用和对应回包。最新策略已归档时才补入摘要。GCWM-Mem 提供当前目标、双手操作状态和相关物体仍有效的测量中心。执行记录保留到位、受阻和异常反馈，另附当前 Python 名称和函数索引。两次重建之间保持摘要不变，按顺序追加新交互。移除旧图时积累 8 轮可归档记录即可重建，否则需积累 24 轮，且上一轮输入达到 60,000 tokens 或缺少用量记录。

重建时保留开场、里程碑参考图、最近两组图像和最新动作参考帧，仍受总图数上限约束。已有选定多视角实测的边线或轮廓候选图可在压缩时优先移出，保留最新一组。可用 `robo.show(camera, step=n)` 回查原图，用 `json.load(open('history_R24.json', encoding='utf-8'))['R1']` 查看早期调用与结果，文件名以当前摘要为准。历史不授予执行权限。

同相机原图与之前已发且仍可见的原图完全一致时，若新步同时提供总览，可保留新步标题并引用前图。同一批次内完全相同的观察拼图或同一步里程碑图片也可共享像素。请求日志的 `images` 只列实际发送的图片，`image_edits` 按内容位置记录替代文字，供复盘还原。

`messages.json` 保留调用及原始工具回包。`request_log/requests.jsonl` 的 `stage_through` 指向 `openai_events.jsonl` 中对应的 `history_stage` 摘要。按模型回报汇总 `cache_hit_rate` 和 `uncached_input_tokens`，输入量已知但缺少缓存统计时这两项为空。

模型优先取 [deploy.yml](deploy.yml) 的 `model`，其次取 `GCWM_MODEL`，缺省使用 `gpt-6-sol`。网关与 SAM3 沿用 GCWM_15 的启动配置。启动脚本读取 Lite 目录下的可选 `.env` 或原版配置。勿提交凭据。

固定提示见 [lite_prompt.py](../GCWM_15/GCWM/src/GCWM/lite_prompt.py)。接口签名按运行时代码生成，每个方法和属性的用途通过 `API_COMMENTS` 维护。查看离线组装结果时可在 GCWM_15/GCWM 目录使用已安装依赖的 Python 运行下列命令。

```bash
PYTHONPATH=src python -c 'from GCWM.play import build_prompt_parts; from GCWM.prompt import TaskCard; print(build_prompt_parts(TaskCard("arx_x5","example",0,"",[]), lite_mode=True, images="on-sim-step", feedback="pure")[0])'
PYTHONPATH=src python -m pytest -q tests/test_lite_prompt.py tests/test_lite_review.py tests/test_lite_motion.py
```

实际首轮消息由固定提示、任务卡、开场图及可用的示范组成。工具定义单独发送。每局的 `prompt.txt` 可用来核对该局文本。
