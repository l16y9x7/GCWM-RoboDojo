# GCWM_1.5 Agent Track 合规检查报告

依据：`AGENT_TRACK_RULE.md`（RoboDojo Agent Track rule）
范围：`policy/GCWM_1.5/` 下的源码、配置、文档，以及与本策略相关的 git 历史
日期：2026-12-07

**复查说明**：本报告已按工作区中尚未提交的两处修改更新：`GCWM/src/GCWM/play.py` 中 `planner_error` 的注释，以及 `GCWM/tests/test_robodojo_motion.py` 中 `locate` 几何测试的注释。两处都只改了注释，没有改代码逻辑。受影响的条目是第二节第 3、4 小节、总表和整改清单第 1、2 项。

## 一、总体结论

在运行时代码中，没有发现明确违反信息访问规则（第 1、2、4、6 节）的实现。任务提示只取官方 Detail Description，系统提示与任务无关，不读取仿真器真值，没有按任务预置流程或轨迹，episode 之间也不共享状态。

主要风险集中在两处：

1. **第 3 节（禁止用布局 rollout 反馈迭代优化）存在实质性风险。** 测试代码原注释表明，通用工具 `locate` 的几何行为是根据 RoboDojo `stack_blocks` 布局上的运行结果修正的；提交历史中也有 "fault analysis"、"fault recovery" 等改动。开发日志声称参数来自自建场景，二者不一致。当前修改删去了注释中关于 RoboDojo 的表述，但原表述仍保留在提交 6e98cf7 中，修正依据也还没有写入开发日志，所以风险等级不变，仍需说明或整改。
2. **第 5、7 节（公开日志与披露）材料不完整。** 主模型名称和版本没有固定，开发日志没有记录评测结果，也没有说明依赖的第三方模型和数据索引。按规则，这会影响官方核验和榜单认可。

此外有一个功能缺陷：批量评测时官方演示数据很可能读不到。它不违规，但会让实际行为与文档描述不符。

| 等级 | 条款 | 问题 | 简要说明 |
| --- | --- | --- | --- |
| 高风险 | §3 | 通用工具疑似根据 RoboDojo 布局运行结果调整（注释已改，依据未说明） | 原测试注释写明 `locate` 的抓取角修正来自 `stack_blocks` 上的实测结果，与开发日志"参数来自自建场景"的说法矛盾。原文仍在提交 6e98cf7 中，需在日志中说明依据，或披露为偏离项 |
| 部分整改 | §3 / §6 | `planner_error` 注释已改为"照常上报"，代码中无重跑路径；仍需在日志中承诺正式评测不重跑 | 会话中途 provider 失败时机器人可能已经动过，重跑这类 episode 属于选择性重跑。代码层面已无问题，只差日志中的书面承诺 |
| 不合规（披露） | §5 / §7 | 主模型未固定，日志无结果，第三方模型与依赖未披露 | `deploy.yml` 中 `model: null`；复核模型 `gpt-6.2-astra`、SAM3、演示数据 revision 和 `task_index.json` 都没写进日志；日志没有分数和失败分析。缺这些材料，官方无法核验 |
| 需说明 | §6 | 同一提交改动了评测侧环境代码 `layout_manager.py` | ff4ed3f 给 `is_stable` 补传了漏掉的 `env_idx` 参数，是 bug 修复，不涉及成功判定。但规则禁止改环境，本地结果又是在改过的环境上得到的，需在日志中注明，并与策略提交分开 |
| 功能缺陷 | §2 | 批量模式下 `log_task_name` 始终为空，演示数据不可用 | `model.py` 构造 `runtime` 时没有写入 `log_task_name`，批量评测中取到的任务名为空，查看演示数据的技能实际不起作用。不违规，但与文档描述不符 |
| 合规 | §1 §2 §4 §6 | 提示来源、演示数据使用、通用技能库、episode 隔离 | 任务提示只取官方描述，演示数据来自官方目录且固定 revision，技能库不按任务分支，episode 之间不共享状态 |

## 二、分项检查

### 1. 第 1 节 官方任务描述：合规

- 任务文本只来自 `obs["extra_info"]["detailed_instruction"]`（`GCWM/src/GCWM/hosts/robodojo_native.py:71`）。缺少该字段时退回 `instruction`，只在旧客户端或测试场景中触发。
- 任务名和 seed 不进入提示（`prompt.py:258` 的说明，`model.py:166-172` 中 layout 固定为 -1）。
- 系统提示（`arms.py` 中的 `CELLS_CONTRACT`、`SCORING_NOTES` 和规划、运动、抓取规范）对所有任务相同，没有按任务分支。`SCORING_NOTES` 只写"遵循任务的评分条件、分层得分"，没有补充检查器阈值或公式。
- `knowledge/robodojo_xpl_rgb.md` 中的数值（桌面 z = 0.765、基座位置、TCP 偏移 0.145 m、`reached` 容差 0.01 m / 5°）描述的是机器人和工具本身，不是检查器容差。

### 2. 第 2 节 允许的信息：基本合规，有一个功能缺陷

合规部分：

- 演示数据读取（`demonstrations.py`、`demo_reader.py`）校验了数据源为 `RoboDojo-Benchmark/RoboDojo` 的 `data/RoboDojo_ee_lerobot_v30_video`，并固定 revision `118aedd7…`，属于官方 data 目录。
- 读取发生在 episode 线程内，由第一个观测触发（`model.py:115-125`），晚于 episode 开始时间。
- 交给模型的只有头部相机帧网格、指定帧图像、夹爪开度和夹爪开合事件，不包含可直接回放的关节动作序列，不构成轨迹回放。
- 任务名只用于选取对应的演示数据。第 4 节明确允许这种用法。

功能缺陷：

- `demonstrations.py:31-36` 的 `task_for_episode` 在存在 `batch_id` / `item_id` 时返回 `runtime["log_task_name"]`。但 `model.py:190-226` 构造 `runtime` 时并不写入 `log_task_name`，平台身份字段的白名单里也没有它。结果是官方批量评测中 `task=None`，演示数据始终不可用（`"No reference available"`）。`tests/test_demo.py:14` 手动传入了该键，所以测试没有暴露问题。这一点不违规，但开发日志和 `GENERAL_SKILL_LIBRARY.md` 描述的"可查阅官方示例"在正式评测中实际不会生效，建议修复或在披露中说明。
- `task_index.json`（任务名到数据集 `task_index` 的映射）是测试前在本地准备的文件，仓库中没有。它只是索引，不含任务知识，但应作为"任务相关资源"披露（§7）。

### 3. 第 3 节 禁止用布局 rollout 反馈迭代优化：高风险

**3.1 通用工具疑似根据 RoboDojo 布局结果调整**

`GCWM/tests/test_robodojo_motion.py:673-676` 的原注释（提交 6e98cf7 引入，更早的 GCWM 版本中已存在）：

> in RoboDojo the blocks of stack_blocks, all square to the table, came back with a grasp_yaw of 44 to 47 degrees. The fingers have to close across two faces.

这说明开发者在 RoboDojo 的 `stack_blocks` 布局上运行过 `locate`，观察到抓取角错误，随后修改了几何估计并加了回归测试。规则 §3 禁止使用本地或官方 rollout 的"失败、轨迹或执行记录"来改进工具或技能库，汇总多任务也不例外。

它与开发日志的说法冲突。`DEVELOPMENT_AND_EVALUATION_LOG.md` 写的是"测量参数来自自建测试场景……不代表在 RoboDojo 官方评测任务上测得的成绩"。

**复查**：工作区修改把该注释改为几何推导（"an estimate that follows that axis returns a grasp_yaw about 45 degrees off the faces"），不再提及 RoboDojo 和 `stack_blocks`。被测的 `locate` 代码和测试断言没有变化。这项修改不能消除风险，原因有两点：

- 原注释记录的是修正的来历，改写注释不改变这段来历；原文仍在 git 历史中，官方核验时可以查到。
- 开发日志没有同步补写修正依据。

如果修正确实来自自建场景，还需在开发日志中写明对应的场景和测量；如果来自 RoboDojo 布局运行，只改注释而不披露，会比原状态更难解释，应按 3.3 的建议披露或回退。

**3.2 提交历史显示存在基于故障分析的迭代**

本策略的提交记录中有 `fault analysis skill buff GCWM-1.5`（ff4ed3f）、`policy update GCWM-1.5, fault recovery…`（6cb5904）、`grasping advice`、`more advice` 等多次提示与技能改动。仅凭提交信息无法判断分析对象是不是 RoboDojo 布局上的运行。如果是，就落入 §3 的禁止项："基于评测结果修改提示策略、harness 或共享技能库"。

**3.3 建议**

- 核实上述修改的依据。若来自 RoboDojo 布局运行，按规则应披露为偏离项，或在冻结前回退到不依赖这些反馈的版本。若来自自建场景，应修改测试注释并在开发日志中写明依据。
- 后续开发只使用自建场景和官方演示数据，并在日志中记录每次改动的依据。

### 4. 第 3、6 节 重跑与选择性报告：部分整改

- `play.py:359-371` 的规划器重试只在"模型一次工具调用都未发出"时进行，此时机器人没有动过，episode 状态不变。这属于基础设施层面的 API 重试，本身合规。
- `play.py:401-411` 把"会话中途 provider 失败且未调用 finish"标为 `planner_error`。原注释写着 *"an infrastructure failure, to be rerun rather than counted against the agent"*，而此时机器人可能已经执行过动作。§3 禁止"重跑单个任务以提高分数或挑选结果"，§6 禁止"选择性报告成功的重试"。
- **复查**：工作区修改把注释改为 *"The status records why the episode ended; the episode is reported as it stands, like any other."*，与规则一致。本目录代码中没有根据 `planner_error` 触发重跑的路径，该状态只写入结果记录。
- 仍需完成：在开发与评测日志中写明正式评测中 `planner_error` 按失败计入、不重跑，并报告全部原始结果；若确需按基础设施故障处理，应事先与委员会约定。
- 最近的提交 `add retry`（f03eb30）修改了 `robodojo_env/sim_execution/result_publisher.py`、`runtime.py` 等平台侧结果发布代码。这些文件不在本策略目录内，本次没有逐行审查。按关键字检索，`runtime.py` 中的重试针对的是执行资源释放、会话结束、结果和视频上传，没有看到 episode 级重跑；如有遗漏，同样按上面的原则处理。

### 5. 第 3 节 episode 隔离与冻结：合规

- 每个 episode 在独立结果目录下新建 workspace，旧目录先 `rmtree`（`play.py:50-57`），harness 文件每次重写（`harness.py:272`）。
- `failed_approaches.json` 和执行复核记录只写在当前 episode 的 workspace 中，不跨 episode 读取。
- `reset` 时丢弃旧 Bridge 并新建（`model.py:94-102`），`eval_batch: false` 保证一个会话只驱动一个环境。
- SAM3 服务的特征缓存按图像摘要命中，不携带任务信息。
- 运行时没有写回技能库、提示或模型权重的路径。

### 6. 第 4 节 通用技能库：合规

- `GENERAL_SKILL_LIBRARY.md` 列出的技能（状态读取、分割、定位、反投影、运动、插入、交接、回零、查看演示）都与具体任务无关，没有按任务名、seed 或布局选择代码路径。
- 代码中没有预置的任务流程、路点或轨迹。抓取、放置、插入、交接等规范是通用操作原则。
- 唯一与具体任务相关的内容是第 3 节提到的原测试注释（现已改写），它反映的是开发过程问题，不是运行时按任务切换。

### 7. 第 6 节 观测与执行边界：基本合规，一项需说明

合规部分：

- 环境访问只有 `env.step`、`env.get_obs`、`env.get_status`（`hosts/robodojo_tools.py`、`hosts/robodojo_native.py`），没有读取物体位姿或仿真器内部状态。
- 运行期间没有任务成功标志：`_reported_success()` 恒为 `False`（`robodojo.py:675`）。`environment_success` 取自评测客户端在 episode 结束后回传的结论（`xpolicylab_robodojo.py:54`、`play.py:391`），只写入记录。
- 所有动作通过官方接口执行，`robo.wait` 照常消耗步数，没有自行重置环境或扩展动作预算。
- `give_up` 需经独立复核模型批准，然后回零并结束，属于正常的提前终止。

需说明：

- 提交 ff4ed3f 同时修改了评测侧代码 `robodojo_env/env/scene_manager/layout_manager.py`（给 `is_stable` 补了 `env_idx` 参数，看起来是修 bug）。§6 禁止"修改环境、评测器或检查器"。官方评测使用官方环境，所以这项改动不影响正式结果；但本地开发结果是在改过的环境上得到的，应在日志中注明，并把环境侧修复与策略提交分开。

### 8. 第 5、7 节 公开日志与披露：不合规（材料缺失）

`DEVELOPMENT_AND_EVALUATION_LOG.md` 自述为"回顾性说明"，不报告任何分数和失败分析。对照 §5 和 §7，缺少以下内容：

| 要求 | 现状 |
| --- | --- |
| 主模型提供方、模型标识、固定版本、推理参数 | `deploy.yml` 中 `model: null`，由环境变量 `GCWM_MODEL` 决定，未记录 |
| 第二个模型（执行复核与放弃复核） | `gpt-6.2-astra` 硬编码在 `execution_review.py:24` 和 `deploy.yml`，未在日志中作为第三方 API 披露提供方、版本和推理参数 |
| SAM3 版本与服务地址 | 只在 `launch.json` 中有本地 URL，未披露检查点版本 |
| 演示数据版本与文件清单 | revision 写在代码里，日志没有记载；`task_index.json` 未提供 |
| 各版本与开发历史的对应关系 | 只记录了一个基线提交 `53a66f6c`，而本目录的 git 历史中有 18 个提交 |
| 汇总观测、分数、失败分析与官方评测记录 | 全部缺失 |
| 可复现的执行说明 | `launch.json` 写死了 `/data4/skylar/...` 等个人路径和 `stack_blocks` 占位任务名，不能直接复现 |

其他与 §7 相关的事项：

- **评测时长**：`budget_s: 5400`（每 episode 最长 1.5 小时），`max_turns: 300`。在默认并发 3×8×1 下，应估算总时长是否在三天上限内，并在提交时说明。
- **并发**：`launch.json` 的 `max_instances: 30` 与默认并发配置相容。

## 三、整改清单（按优先级）

1. 查清 `locate` 几何修正，以及 "fault analysis / fault recovery" 系列改动的依据。若使用了 RoboDojo 布局运行结果，应主动披露为 §3 偏离项，或回退相关改动；若没有使用，应在日志中写明依据。（测试注释已改写，但依据尚未写入日志，本项未完成。）
2. 明确正式评测不重跑 `planner_error` episode，所有原始结果一律上报。（`play.py:407-409` 的注释已改正；仍需在日志中写明这一做法。）
3. 在 `deploy.yml` 或日志中固定主模型名称、版本和推理参数；补充 `gpt-6.2-astra`、SAM3 和演示数据（revision、`task_index.json`）的披露。
4. 修复 `log_task_name` 未传递的问题，或在文档中说明批量评测时演示数据不可用。
5. 把环境侧修改（`layout_manager.py`）从策略提交中分离，并在日志中注明。
6. 按 §5 补全开发与评测日志：版本历史、技能库变更、汇总结果与失败分析、官方评测记录。
