# GCWM_15 接口变更记录

更新于 2026-12-23 · Lite v127 与共享执行层 · [按版本查看开发与评测日志](DEVELOPMENT_AND_EVALUATION_LOG.md)

改动前先查接口和**回归约束**。改动后在相应接口下追加日期、版本、触发原因、旧行为与新行为，列出应当拦截和仍应放行的例子，附对应测试。同一执行分支影响多个入口时，一并更新。纯缺陷修复沿用当前版本。修正旧规则时说明替代关系，保留原记录。

历史按开发日志、仓库提交和现有测试回填。版本指可核对的行为记录，不推断首次引入日期。缺少可追溯版本的条目标注为基线。当前签名包含兼容入口，工具参数后的 `?` 表示可选。点击测试名可打开对应文件，按名称搜索可定位用例。

## GCWM_15_Lite v125 · 2026-12-17 · 精简执行校验

同日各接口的「Lite v125 Bug 修复」补充「Lite v125 精简校验」中的释放清理和抓取误差处理。精简校验替代 Lite 早期的逐手强制分配、原地释放强制标点、带图推进重复复核、双持转角上限和缺测即拒绝自验。标准版沿用原约束。

## GCWM_15_Lite v125 · 2026-12-17 · Bug 修复

明确动作参数与物体结果，保留旧脚本和单模型运行方式。按接口查看下方修复及回归用例。

## GCWM_15_Lite v125 · 2026-12-16 · 动作结果与恢复

固定提示、公开签名和模型配置沿用 v124。内壁试移与连续腕图监测在共享执行层生效，间距解析也能识别简写的左右方位。Lite 在原有自验中复用间距记录，增加释放复核、入座反馈、掉件恢复与双持提醒。按下方对应接口查看约束和回归测试。

## GCWM_15_Lite v124 · 2026-12-16 · 同轮条件执行提示

此前提示要求检查预计到位和实际到位，未说明如何在一次 Python 调用中决定继续或停止。新版引导主模型在夹距不变的自由空间中对等价动作提前排序，并在运动后逐段读取实际结果。需要新图时结束本轮。试提后确认物体跟随，释放后确认稳定再撤手。公开签名、预检返回、实际运动保护和图谱不变。以下分接口记录提示约定，不增加强制执行流程。

## GCWM_15_Lite v123 · 2026-12-16 · 规划提示

仅调整 Lite 固定提示。补充 `robo.move_both` 的适用条件，明确两手先后到达都安全时再合并独立动作，路径冲突可缩短或分开。说明临时前置目标可用 `plan.add_milestone(..., before=mid, critical=False)`，完成后回到原目标。任务要求仍为关键目标。保留有收益的局部修正，重复尝试没有进展时再考虑改变操作方法。未增加接口、审核或执行条件。见 [`test_lite_strategy_pairs_safe_moves_and_allows_local_recovery`](GCWM/tests/test_lite_prompt.py)、[`test_lite_first_request_example_and_audit_isolation`](GCWM/tests/test_lite_prompt.py)。

## GCWM_15_Lite · 2026-12-16 · 单模型对照

新增独立策略入口，复用 v122 的公开接口。下列标有 Lite 的行为只对该入口生效，默认 GCWM_15 继续执行原版逻辑。目标登记、图谱与实际运动结果保留。自评不能保证物体已经达到目标。

**参数说明补充**　首批六局均混用了两种 `evidence`，并给 `observe` 传入字符串关系。保留公开参数名和检查逻辑。示例将 `plan.add_milestone` 的 `refs` 写成非空对象列表，区分 `verify.check` 的结果描述和 `observe` 的当前相机名、可选关系二元组，给出 `triangulate` 的多视角元组列表。原相机名和配对方式仍可用，旧帧或无效格式仍拒绝。

**运动参数补充**　注明 `preview_routes` 的候选和分段上限、段级 `contact`、`move_both` 的静止命令，以及 `set_gripper` 指定开度的条件。抓取说明区分入位所需最大宽度、单侧误差和接触点。提醒 `preview_transport` 只预检几何，`grasp_check` 后仍需核实实际夹持。本次不改变碰撞、夹距或闭爪授权。见 [`test_lite_first_request_example_and_audit_isolation`](GCWM/tests/test_lite_prompt.py)、[`test_lite_distinguishes_geometry_from_grasp_and_stationary_commands`](GCWM/tests/test_lite_prompt.py)。

**接口说明与技能选择**　43 个方法、2 个只读属性各增加一句用途注释。签名从机器人类读取，注释按成员名匹配。新增或删除接口时，测试会检查漏注和过期条目。5 项组合技能由现有运动命令实现，4 项技能可直接调用。里程碑无需填写技能名，动作归属和双臂分配规则不变。见 [`test_lite_comments_match_every_live_method_and_property`](GCWM/tests/test_lite_prompt.py)、[`test_lite_skills_distinguish_compositions_from_callable_methods`](GCWM/tests/test_lite_prompt.py)。

## v122 · 2026-12-16 · 抓前规划与纠错反馈

本次沿用公开签名。动态反馈只取本局计划、工具回包、公开图像和动作反馈。未引入剩余步数、额外倒计时或评分输入。接口下分别记录变动和对照。

## v121 · 2026-12-15 · 物体身份与里程碑

v120 按工具使用的名称建节点，改名或拆分保护盒可能让同一物体的记录分散。现在 `play_episode` 为每局建立独立的物体清单，绑定主计划和审核记录。先声明物体，再用 `refs` 把目标关联到物体或双手。缺少清单或里程碑时，运动在发往后端前被拒绝。未绑定图谱的旧记录仍可按旧方式回放。

图谱归档 `scene_memory.json` 中，`entities` 与 `aliases` 记录名称，`goals` 记录目标、引用及验收状态，决策中的 `milestone_refs` 保留调用时的对象关系。仅已完成且审核结论为 `approved` 的目标记为获批。另修复了[零步拒绝后丢失尖端几何](#robo-set_gripper)和[重复清理尖端破坏撤离记录](#robo-held_tip)。

新增 `held_tip_clear` 事件，记录所属手、物体、抓持周期及撤离参照是否保留。`zero_step_refusal` 记录已确认的零步拒绝，重复原因按当前物理状态和同一只手的抓持周期计数。`verified_exits` 由执行层在实测撤离后提供，若夹爪尚未全开，本轮反馈单独提示该状态。历史记录不授予执行权限。

<a id="robo-objects"></a>

### `robo.objects`

`robo.objects(names=(), *, aliases=None) -> dict`

- **2026-12-18 · Lite v125 提示**　补上别名到已有标识的映射示例，避免给同一个物体重复登记。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-16 · v122 迭代 2**　首次登记时随编号返回一次用法，明确 `locate`、`protect` 使用已登记的身份，搜索新描述需先绑定别名。空清单和未知名称以前都要求查表，现在分别提示登记和返回最多六个已知编号。相似描述仍不自动合并。见 [`test_identity_and_camera_input_errors_stop_without_motion_diagnosis`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v121 反馈修复**　首次登记的名称和编号通过当轮工具回复的 `scene_memory.objects` 进入主模型历史。以后只追加新名称和 `scene_memory.aliases` 中的新别名。仅赋值也能收到，查询和重复登记不触发自动回传。显式查询仍可查看完整主名称表。动态提醒另计。见 [`test_catalog_feedback_accumulates_new_names_without_consuming_alerts`](GCWM/tests/test_scene_graph.py)、[`test_inventory_echo_preserves_plan_and_other_output`](GCWM/tests/test_feedback.py)、[`test_play_episode_requires_scene_refs_and_resets_between_runs`](GCWM/tests/test_scene_play.py)。
- **v121**　传单个名称或名称列表登记物体，返回本局全部主名称到稳定编号的字典副本。省略参数可查询，后续追加不重排。匹配时忽略大小写、空白、下划线和连字符。同类物体需各用可区分的名称。编号由框架分配。
- `aliases={别名: 主名称或编号}` 可绑定同批新登记的物体。别名不另分配编号。拒绝空名、保留编号作新名称、包含 `@` 或斜线的名称以及跨物体的别名冲突。仅在保护盒名称中用 `物体/部件` 表示独立几何。邻近、名称相似或重叠均不能自行合并物体。
- **回归约束**　重复登记不增号，别名冲突整批回滚，新局清空。缺少有效计划时不得动手。见 [`test_declared_names_are_stable_and_distinct`](GCWM/tests/test_scene_catalog.py)、[`test_invalid_alias_rolls_back_entire_batch`](GCWM/tests/test_scene_catalog.py)、[`test_play_episode_requires_scene_refs_and_resets_between_runs`](GCWM/tests/test_scene_play.py)。

<a id="robo-observe"></a>

### `robo.observe`

`robo.observe(name: str, *, evidence: str, orientation=None, relation=None, visibility=None, changed=False, uncertain=False, step=None) -> dict`

- **2026-12-19 · Lite v126 Bug 修复**　同次抓持夹距实测归零后，允许先等待落稳或移开观察，再用当前可见的同一物体与手爪分离记录确认空手。此前只能识别紧挨告警的一轮。缺帧、夹距回升、再次闭爪、新载荷、交接和冲突反馈均不可沿用旧告警。已清理后再报告同一分离，返回 `recovery="cleared"`。见 [`test_lite_loss_survives_settling_until_fresh_separation`](GCWM/tests/test_lite_retention.py)、[`test_lite_delayed_loss_does_not_skip_intervening_evidence`](GCWM/tests/test_lite_retention.py)。

- **2026-12-18 · Lite v125 提示**　明确 evidence 只填写相机名，列出 visible、partial、hidden 三种可见性。描述文字仍须与相机名分开。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-17 · Lite v125 精简校验**　关系中未被对象名占用的 `left`、`right` 可指手臂。允许单独报告 `changed=True` 使旧观察失效，不增加抓持或释放证据。见 [`test_lite_observation_shorthand_never_confirms_a_grasp`](GCWM/tests/test_visual_reports.py)。

- **2026-12-16 · v125**　Lite 仅对实测闭爪受阻、同一抓持实测夹距归零的异常，接受当前已送达视角下同一对象清晰可见、已与对应手分离的变化报告。此时返回 `confirmed_empty`。单独的文字、旧帧、遮挡或开度指令均不足以确认空爪。见 [`test_lite_loss_recovery_never_uses_an_unconfirmed_empty_hand`](GCWM/tests/test_lite_retention.py)。

- **2026-12-16 · v122 迭代 12**　视角不明的方向标签保留在快照中，后续看清不单独构成姿态变化。仍与同一姿态周期内上一个明确方向比较。显式变化、真实方向冲突与关系改变维持原保护。见 [`test_new_wrist_direction_preserves_fresh_proxy_after_unclear_head_view`](GCWM/tests/test_orientation_refinement.py)、[`test_unknown_views_do_not_erase_the_last_concrete_direction`](GCWM/tests/test_orientation_refinement.py)。

- **2026-12-16 · v122 迭代 2**　错误的相机名直接返回可选相机。要求本步已送达，拒绝自由文本。仅当本轮没有动作、复核图或其他暂停原因时省去物理纠错。见 [`test_bad_identity_after_motion_keeps_the_review`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v121 Bug 修复**　模型用里程碑里的手臂标识报告抓持关系时曾被当成未知物体。关系的另一端现在也接受 `@left`、`@right`。主体仍须是已登记实物。视觉报告不改变实测抓持、接触权限或释放保护。对应手移动、改变夹距或出现抓持异常后，原关系待复核。见 [`test_observe_arm_relation_is_visual_only`](GCWM/tests/test_visual_reports.py) 和 [`test_arm_relation_expires_only_with_affected_endpoint`](GCWM/tests/test_visual_reports.py)。
- **v121**　两帧回放中，模型把变化留在工作区，图谱只记录计划。现在可用已有 ID、主名称或别名登记视觉变化。`evidence` 取当前步已送达的相机名。`step` 默认当前步。主要空间关系用 `(关系, 对方编号)`，可见性为 `visible`、`partial` 或 `hidden`。只填有变化的项，存疑时标 `uncertain=True`。
- `visual/<ID>/<字段>` 保存来源、步号和 `reported` 或 `uncertain` 状态。主要关系可从两端查询。返回 `object_id`、`snapshot_id`、`conflicts`、`invalidated`。用稳定的单词标签表示姿态和关系。标签冲突、关系对象改变时提醒复核。观察到移动或旋转时传 `changed=True`，即便没有旧标签也会把物理动作前的几何标为待复测。同义长句不作自动语义比较，遮挡不删除物体。
- **回归约束**　拒绝未登记对象、旧帧和未送达相机。单独的视觉描述不得批准验收、改变抓持或撤离状态、移除碰撞保护。v125 的空爪恢复还要求当前抓持周期的实测证据。见 [`test_observe_requires_delivered_current_camera`](GCWM/tests/test_visual_reports.py)、[`test_observe_relation_uses_existing_ids`](GCWM/tests/test_visual_reports.py)、[`test_visual_conflict_preserves_protection_until_fresh_measurement`](GCWM/tests/test_scene_graph.py)。

## v120 · 2026-12-15 · GCWM-Mem 动态场景记忆

此前几何编辑会清空同一起点受阻的提示，持物复核集中在动作端点。本版将单局物体、关系、观测、快照和决策关联起来。每次预检或执行记录当时可见的关系，单局结束归档 `scene_memory.json`。新增两个可选 Python 接口。固定提示和已有方法签名不变。

**2026-12-15 · v120 Bug 修复**　补充保护原先只在定位后生成，Insert 工作手未监测夹距，姿态复核接受了不能区分正反面的描述，完整搬运预检与预接近检查各自判定。以下相关接口追加了修复后的约束。保持原公开签名和固定 Prompt。

<a id="robo-memory"></a>

### `robo.memory`

`robo.memory(name: str, *, proxies=(), center_xyz=None, error_mm=None, cameras=(), step=None, snapshot_id=None) -> dict`

- **2026-12-23 · Lite v127**　重复尝试会覆盖旧入位信息。现在分周期记录夹距、开度和异常来源，具名查询仅返回关联记录。未绑定的记录仅作为目标历史，闭合到零、自报或接触意向均不证明抓持结果。见 [`test_zero_opening_is_not_a_loss_or_an_authorization`](GCWM/tests/test_attempt_receipts.py)、[`test_pick_description_is_intent_not_physical_evidence`](GCWM/tests/test_attempt_receipts.py)。

- **2026-12-23 · Lite v127**　以往只保存带抓取意图的历史。现在独立记录最近一次失败尝试的入位、实测夹距和失败阶段。有明确对象才关联到该物体。缺失身份时只在对应手和里程碑内反馈，不把自报失败当成掉件。见 [`test_untagged_attempt_stays_with_the_hand_and_milestone`](GCWM/tests/test_recovery_memory.py)。

- **2026-12-22 · Lite v127**　`pick_history` 返回同一物体最近四次有明确意图的抓取。按手和抓持周期关联入位、闭爪、试提跟随及掉件证据，历史快照保留当时的判断。见 [`test_untagged_closure_uses_intent_for_history_only`](GCWM/tests/test_pick_memory.py)。

- **2026-12-22 · Lite v127 Bug 修复**　落位意图仅记录到位预检通过的方案。单次失败的重试线索与已选择方案分开，目标变化后失效。见 [`test_standalone_retry_survives_failed_sweep_until_goal_changes`](GCWM/tests/test_transport_intent.py)。

- **2026-12-21 · v126**　无跟随证据时使旧位置和上一段跟随结论失效，不生成新的失败、风险或复测通知。确认本段跟随也不推算缺失的绝对坐标。见 [`test_unobserved_slide_retires_previous_success_without_inventing_a_failure`](GCWM/tests/test_lite_placement.py)。
- **2026-12-20 · Lite v126**　持物期间保留试提的远端滞后观测及来源步号，结束抓持后不沿用。该信息只影响可选调速建议。见 [`test_trial_lag_is_visible_after_another_action_and_never_pauses`](GCWM/tests/test_lift_flow.py)。

- **2026-12-19 · Lite v126**　旧卡片只保留完成结论，后续轮廓矛盾容易丢失。图谱在 `goal/M*` 分开保存完成来源、数值支持和时刻明确的轮廓估计。仅匹配唯一的物体对和间距要求，重复警告合并，旧快照不变。见 [`test_later_outline_warning_survives_plan_sync_and_compression_without_mutating_old_claim`](GCWM/tests/test_completion_memory.py)、[`test_no_association_by_proximity_or_repeated_limits`](GCWM/tests/test_completion_memory.py)。

- **2026-12-19 · Lite v126**　通过唯一物体关联的双视角测量可在 `outline/<ID>` 回查。记录当前平面、尺寸、时刻和误差。换位或保护盒位置、尺寸变化时撤销旧平面。已知基准的相对高度可随新支撑面换算，基准矛盾时保留可信平面、舍弃有冲突的尺寸。见 [`test_only_real_base_evidence_transfers_height_after_a_move`](GCWM/tests/test_outline_memory.py)、[`test_base_hypotheses_resolve_per_dimension_independent_of_order`](GCWM/tests/test_outline_memory.py)。

**2026-12-19 · Lite v126**　单次夹距归零可能被泛化到其他抓法。图谱将掉件证据绑定物体、手臂和抓持周期，区分入位指令与闭爪实测。上下文压缩保留这一记录，同一只手换目标后不沿用原入位参数。见 [`test_loss_feedback_carries_measured_gap_and_command_separately`](GCWM/tests/test_lite_grasp_scope.py)、[`test_entry_cannot_be_transferred_to_another_subject`](GCWM/tests/test_lite_grasp_scope.py)。

- **2026-12-18 · Lite v125 完整搬运**　同一目标、物体和手臂可用先前的落位意图重算当前路线。换目标或改目标描述后不继续沿用。实时 `transport_options` 只提供条件、预估保护盒和可复检参数副本，历史快照不提供行动许可。见 [`test_placement_history_is_scoped_to_actor_goal_and_item`](GCWM/tests/test_transport_search.py)。

- **2026-12-18 · Lite v125**　按推荐中的保护盒名称读取 `grasp_candidates`。条目是可编辑的搬运预检参数副本。只在当前目标、场景和位姿下有效，历史快照不提供可执行参数。见 [`test_lite_grasp_candidates_expire_with_original_context`](GCWM/tests/test_automatic_grasps.py)。

- **2026-12-17 · Lite v125**　预检原因摘要会截断数值。另存 `grasp_constraints`、同场景同手同目标的 `grasp_trials` 极值及上一类失败。极值间未必都试过。目标保留显式实测验收的编号、步骤、读数、误差、字段和结论，保留原物体观测。见 [`test_lite_transport_failure_reaches_memory_without_creating_live_evidence`](GCWM/tests/test_grasp_constraints.py)、[`test_goal_keeps_numeric_receipt_without_changing_object_state_or_feedback`](GCWM/tests/test_goal_receipts.py)。

- **2026-12-17 · v125 精简与修复**　无位移或偏转量测的释放观察仍入图，去掉无条件的撤手提示。物体再次运动后，不再推送本轮已经失效的旧结果。明确矛盾和另一只手的有效风险保留。见 [`test_partial_open_archives_every_view_but_only_reports_measured_motion`](GCWM/tests/test_lite_placement.py)、[`test_motion_expires_only_the_affected_seat_hint_in_the_same_cell`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · v125**　Lite 为物体记录 `outcome/<ID>/<effect>`，区分 `slide_followed`、`seated`、`retained`、`release_footprint_stable`。三态仅描述该步的具体观察，受扰后的旧状态只在历史快照中可查。见 [`test_slide_and_seat_results_have_separate_scopes`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · Lite**　可读取显式选中的 `feature/对象ID/标签`。同一时刻、同一标签下指标不同或误差区间不相交，保留两份证据并标记 `conflict`。物理运动后仅在历史快照中保留。与保护盒、接触和验收证据分开存储。见 [`test_feature_memory_retains_conflict_without_granting_geometry`](GCWM/tests/test_vision_api.py)。

- **2026-12-16 · v122 迭代 12**　重新抓持时将本手上次抓持的证据检查和零步拒绝移出当前输入。历史快照和另一只手不受影响。见 [`test_new_pinch_retires_old_release_and_refusal_only_for_that_arm`](GCWM/tests/test_pickup_scope.py)。

- **2026-12-16 · v122 迭代 8**　原位重闭时，`body="payload"` 指向载荷接触的外部物体。旧版会把它误写成手中物体，纠错与姿态风险也跟着错位。现在以明确交接、夹爪目标、同手连续的原位重闭证据区分抓持主体。证据失效时保留未知。抓持、操作与载荷复核记录在同一快照更新，历史快照不改。见 [`test_reclose_keeps_subject_not_payload_obstacle_and_expires_old_fit`](GCWM/tests/test_scene_graph.py)、[`test_payload_contact_cannot_create_or_revive_an_unverified_subject`](GCWM/tests/test_scene_graph.py)。

- **2026-12-16 · v122 迭代 7**　抓持、碰撞、滑移或观测变化使物体几何失效时，关联保护盒继续参与碰撞检查，图谱中的外形估计标记为待复核。只在连续预检失败的纠错请求中提供同一目标已声明夹爪接触的保护盒合并尺寸和最大夹距，排除持物、归属不明或过期的估计。见 [`test_stalled_pickup_geometry_uses_only_current_target_envelope`](GCWM/tests/test_strategy_memory.py)、[`test_displaced_proxy_is_not_grasp_geometry_or_automatically_removed`](GCWM/tests/test_strategy_memory.py)。

- **2026-12-16 · v122 迭代 6**　预检诊断在同组候选还存在其他拒绝原因时保留 `bounds_recheck`。旧策略记录只供回看，几何更新后不再将复测要求带到当前操作。见 [`test_prior_bounds_notice_survives_a_mixed_stall_but_expires_on_edit`](GCWM/tests/test_strategy_memory.py)。

- **2026-12-16 · v122 迭代 4**　预检反馈含明确的 Slide 拒绝时，图谱在诊断中单独保留旧手动焦点，按实际滑动物体和操作记原因。普通候选不继承同组其他候选的技能。见 [`test_structured_slide_failure_preserves_focus_but_records_actual_operation`](GCWM/tests/test_strategy_memory.py)。

- **2026-12-16 · v122**　将同一抓持中的待补证、通过复核、搬运方案和预检受阻建议写进快照。按实物、目标引用、手和抓持周期区分。重测通过只结束对应的补证记录。历史建议不授予动作权限。见 [`test_repeated_check_recovery_keeps_authority_separate`](GCWM/tests/test_strategy_memory.py)、[`test_transport_alternatives_follow_event_order`](GCWM/tests/test_strategy_memory.py)。

- **2026-12-16 · v121 Bug 修复**　可用 `@left` 或 `@right` 只读查询关联的视觉关系和目标，支持历史快照。手臂标识不占物体编号，不能用于登记保护盒或候选坐标。见 [`test_arm_relation_expires_only_with_affected_endpoint`](GCWM/tests/test_visual_reports.py)。

返回单物体的 `object_id`、`snapshot_id` 和关系副本 `facts`。旧快照只读。用 `proxies` 关联现存保护盒。自拟合的世界坐标以米为单位，同时传当前观测步、来源相机，可附毫米误差。自报测量标为候选，不能批准接触、验收、松爪或缩小保护。建议给视觉查询和整件保护盒使用稳定名称。

**v120 Bug 修复**　旧范围内的中心偏差也可能影响贴边路线。两台不同相机、当前步、带误差的自拟合结果可以触发同一物体的边界对照。位移必须超过保护余量和误差，并满足尺寸及高度条件。图谱将对照记录在 `boundary/<名称>`。缺少误差、相机重复或误差覆盖差异时不改变路线判定。见 [`test_uncertain_candidates_do_not_change_collision_geometry`](GCWM/tests/test_scene_memory.py)。

**v121**　按对象身份查找相关事实与目标。正式运行中 `proxies` 只能关联归属相同的已有保护盒，不能借此转移别的物体的几何。在 [`robo.objects`](#robo-objects) 登记别名，在 [`robo.protect`](#robo-protect) 声明部件。

有操作记录时，`operations` 按时间顺序返回截至该快照的最近六条记录。零步拒绝保留记录，释放进度不变。无异常且经实测确认撤离的手可结束 `releasing`，记为 `withdrawn`。只有实测全开才记为 `fully_open`。见 [`test_refusal_has_history_but_does_not_change_progress`](GCWM/tests/test_scene_graph.py)、[`test_dispute_wins_over_release_progress`](GCWM/tests/test_scene_graph.py)、[`test_verified_exit_and_final_open_belong_to_the_same_graph_object`](GCWM/tests/test_release_cleanup.py)。

**回归约束**　新证据不能改写旧决策。别名只用于关系和冲突归属，历史读取与当前证据分开记录。见 [`test_snapshots_and_decisions_are_causal`](GCWM/tests/test_scene_memory.py) 和 [`test_explicit_proxy_and_custom_fit_are_advisory`](GCWM/tests/test_scene_memory.py)。

<a id="robo-preview_pick"></a>

### `robo.preview_pick`

`robo.preview_pick(name: str, arm: str, *, grasp_part: str, approaching_direction: str, closing_axis: str = 'across', center_xyz=None, width_mm=None, axis_deg=None, error_mm=None) -> dict`

- **2026-12-23 · Lite v127**　明确失败对象重新定位后可参考与旧物心的相对位移，按姿态未变的假设给出入位参考。不沿用旧世界落点，不自动重试。见 [`test_only_fresh_measurement_can_translate_an_old_entry`](GCWM/tests/test_recovery_memory.py)。

- **2026-12-22 · Lite v127**　用局部夹取点、沿闭合线的宽度、接近侧和部位长轴生成预接近与直线入位两段候选。按指定闭合线比较等价腕姿和小角度倾斜，复用现有路径预检。根据手指外形计算桌面余量并标注仅指尖可及的方案。模型可将 `candidates[i]` 作为搬运预检的 `approach`，也可以自行选择动作。
- **回归约束**　预检不运动、不登记抓持，不用整物尺寸替代指定局部，不解除其他障碍。见 [`test_pick_returns_replayable_entry_and_remembers_only_actual_closure`](GCWM/tests/test_preview_pick.py)、[`test_named_part_does_not_inherit_whole_object_or_protection`](GCWM/tests/test_preview_pick.py)、[`test_preview_pick_keeps_other_obstacles_and_motion_authority`](GCWM/tests/test_preview_pick.py)。

<a id="robo-preview_grasps"></a>

### `robo.preview_grasps`

`robo.preview_grasps(name: str, arm: str, *, profile, approach, carry, retreat=None, next_approach=None) -> dict`

- **2026-12-18 · Lite v125 Bug 修复**　在 Lite 中保留同一保护对象的截面方向与尺寸供手写搬运路线做条件估算。物体重登记后清除参照，旧圆心、抓取权限和旧路线不随之复用。见 [`test_lite_sweep_advice_skips_unrelated_sections`](GCWM/tests/test_sweep_advice.py)。

- **2026-12-18 · v125 Bug 修复**　原先仅展示最早的三条失败，可能遗漏已通过模拟闭爪的抓法。无解时 `blockers` 按失败阶段和段次优先展示走得最远的尝试，优先覆盖不同阶段，仍最多三条。首项已通过模拟闭爪时，`simulated_close` 提供对应 TCP、入位开度与模拟跨度，仅供诊断。候选排序和预检预算不变。见 [`test_grasp_summary_keeps_late_progress_and_its_own_pickup`](GCWM/tests/test_grasp_search.py)、[`test_grasp_summary_prefers_later_segments_and_keeps_distinct_stages`](GCWM/tests/test_grasp_search.py)。

- **2026-12-18 · Lite v125 完整搬运**　指定路线全部失败时，`transport_checked` 单列额外的全程预检次数。需要人工判断条件的方案仅在 `transport_options` 提供，不混进 `candidates`。见 [`test_explicit_search_separates_conditional_transport_from_unmodified_candidates`](GCWM/tests/test_transport_search.py)。

- **2026-12-18 · Lite v125**　显式搜索仍由调用者给截面，只返回通过指定全程的候选。自动建议复用相同的截面求解，另用当前双视角校核外形和接触点，不改保护盒。见 [`test_two_current_views_confirm_a_section_without_changing_the_collision_box`](GCWM/tests/test_grasp_evidence.py)、[`test_conflicting_or_incomplete_rgb_evidence_does_not_offer_a_profile`](GCWM/tests/test_grasp_evidence.py)。

- **2026-12-17 · v125**　此前需要逐个手算抓点和开度。现可给定世界米制截面中心 `center_xyz`、单侧误差 `error_mm` 与圆半径 `radius_mm` 或沿进给及闭合轴的矩形尺寸 `size_mm=[depth,width]`。截面在指垫高度内有效，保护盒不得当作圆形证据。用两段固定腕姿接近，按新抓点平移后续持物路线。最多预检八组，返回最多三组可传给 `preview_transport(**candidate)` 的参数。未给撤离时只检查到搬运终点。
- **回归约束**　全程保留保护盒、碰撞、调用者声明的接触及预检预算。预测跨度不能作为抓稳证据。平面不得缩宽，左右手及转腕后都须复用同一套几何。[`test_grasp_search_replays_full_chain_with_original_box_and_real_entry`](GCWM/tests/test_grasp_search.py)、[`test_circle_sweep_covers_whole_entry_in_the_local_wrist_frame`](GCWM/tests/test_grasp_search.py)、[`test_grasp_search_respects_obstacles_and_search_budget`](GCWM/tests/test_grasp_search.py)。

- **Lite v125**　同一物体反复入位失败时，可提示一次按已测截面尝试搜索。成功、场景变动或运动后不继续报旧提示。候选已通过时把失败细节留在单条预检和图谱中。见 [`test_repeated_stalled_entry_offers_one_optional_search_hint`](GCWM/tests/test_grasp_search.py)。

<a id="robo-solve_moves"></a>

### `robo.solve_moves`

`robo.solve_moves(candidates: list, *, execute: bool | Literal['route'] = False, milestones=None) -> dict`

- **2026-12-23 · Lite v127**　多个候选仅改变失败段之后的路线时，同批复用确定的失败投影。起始状态、物体、握持、场景或先前路段不同则重算。保留独立报告、顺序、取消检查和原执行选择。见 [`test_failed_lift_shared_only_with_identical_prefix`](GCWM/tests/test_failed_prefix.py)、[`test_prefix_retains_peer_feedback_exact_numbers_and_cancellation`](GCWM/tests/test_failed_prefix.py)。

- **2026-12-23 · v127**　默认只读，`True` 仍只执行首段。显式 `'route'` 才连续执行首个通过预检的候选。搬运计划只派发实际提供的接近段，不派发模拟抓取和后续阶段。未到位时返回该段结果，不切换候选。见 [`test_batch_route_executes_only_explicit_approach`](GCWM/tests/test_solve_moves.py)、[`test_batch_route_stops_at_first_missed_endpoint`](GCWM/tests/test_solve_moves.py)。

**v127** Lite 仅打印候选摘要时，工具回包仍可附带当前位姿的 `placement_check`。更新几何或执行运动后不沿用先前估计。保留候选选择和执行语义。[`test_placement_hint_follows_current_geometry_and_does_not_grant_release`](GCWM/tests/test_outline_registration.py)

- **2026-12-22 · Lite v127 Bug 修复**　按顺序选择首个可行且预计到位的方案。未通过的搬运候选不覆盖原计划，抬升、侧绕和调姿建议不会代替调用者的动作。见 [`test_no_choice_keeps_selected_goal_and_retry_context`](GCWM/tests/test_transport_intent.py)。

- **2026-12-21 · Lite v126**　普通路线包含明确的接收抓取时，所选方案的 `preview.transfer_check` 放在长回包前部。执行首段后，后段仍是运动前的预测。保留搜索顺序、首个可行索引和执行范围。见 [`test_transfer_advice_never_overrules_ordinary_routes_or_solve`](GCWM/tests/test_relay_preview.py)。

- **2026-12-20 · Lite v126 · 决策反馈**　调速和路径选择仍归调用方。保持风险手不动的建议只做几何预检，不替换模型选择，不追加执行。见 [`test_peer_only_option_does_not_replace_selected_move`](GCWM/tests/test_lite_transport_options.py)。

- **2026-12-20 · Lite v126**　批量候选返回的交接建议包含物体名和交接方向。同轮又发生运动时保留交接建议，丢弃依赖旧姿态的调速建议。见 [`test_exchange_advice_survives_same_cell_motion_until_delivered`](GCWM/tests/test_relay_preview.py)。

- **2026-12-20 · Lite v126**　批量比较交接候选时，区分接力位置与最终目的地。接收手后半程受阻时保留诊断，完整通过的候选可正常返回。见 [`test_best_complete_route_selected_instead_of_passing_first_half`](GCWM/tests/test_relay_preview.py)。

- **2026-12-19 · Lite v126 Bug 修复**　取消登记首个载荷即提示的时机。按手和抓持周期在多点测量后提示配对，单次直接插入预检明确横向超差时可附已预检的对齐动作。未指定对应关系时不猜配对，不派发运动。见 [`test_fit_hint_only_once_for_lite_payload`](GCWM/tests/test_rigid_fit.py)、[`test_fit_draft_on_external_miss_is_optional_and_tangential`](GCWM/tests/test_rigid_fit.py)。

**2026-12-19 · Lite v126**　两点同时对齐时可能受关节限位或障碍阻挡。仅在允许绕边旋转的接近阶段选填 `edge_lift`，向量垂直于目标连线，指向远离入口的一侧，长度为允许的最大单端抬高量（米）。优先原目标，额外姿态仍需预检。返回 `fit.edge_setup` 时，`max_error_mm` 对应调整后的接近点，`nominal_miss_mm` 对应原目标。见 [`test_edge_choices_preserve_spacing_and_never_advance_past_the_requested_plane`](GCWM/tests/test_rigid_fit.py)、[`test_optional_edge_lift_rechecks_path_and_reports_nominal_error`](GCWM/tests/test_rigid_fit.py)。

**2026-12-19 · v126**　原接口要求调用者先手算腕姿。新增独立的刚体对齐候选列表，传 `dict(arm=arm, step=measurement_step, fit=[(held_xyz, goal_xyz), ...])`，世界坐标、`tolerance` 和 `error_m` 均为米。单点平移，两点对齐方向，三个非共线点可确定姿态。末端可达但特征点偏离时不选该候选，测量误差触边仅提示。原列表行为不变，`execute=True` 仍只派发首个合格动作。预检不证明实际入座。见 [`test_rigid_points_preserve_offset_and_check_load`](GCWM/tests/test_rigid_fit.py)、[`test_fit_misses_do_not_suggest_wrong_route`](GCWM/tests/test_rigid_fit.py)、[`test_unobservable_axis_skips_only_that_candidate`](GCWM/tests/test_rigid_fit.py)。

- **2026-12-18 · Lite v125 Bug 修复**　多条已查候选均失败时，failure.summary 补充实查数与原因分布。跳过项不计入统计。已输出该摘要时，回包不再重复附加同一份。见 [`test_solve_moves_counts_actual_checks_and_avoids_duplicate_report`](GCWM/tests/test_lite_candidate_feedback.py)。

- **2026-12-18 · Lite v125 Bug 修复**　多条已查候选均失败时保留最后一次 `failure`，另附 `failure.groups`。每组 `indices` 是从零计的原始候选下标，若有 `planned_steps` 则逐项对应。`example` 的接触起点、抓取约束只适用于所标下标。跳过项与预算外候选不计作失败。未给撤离段和显式传入空值的同一搬运方案只查一次。分组不参与剪枝或派发。见 [`test_batch_printed_failure_maps_checked_indices_only`](GCWM/tests/test_solve_moves.py)、[`test_batch_keeps_candidate_specific_contact_and_separate_stages`](GCWM/tests/test_solve_moves.py)、[`test_batch_distinguishes_secondary_grasp_and_entry_failures`](GCWM/tests/test_solve_moves.py)。

- **2026-12-18 · Lite v125 提示**　等价的自由空间动作曾逐项调用预检。现在提示按偏好批量提交，明确 `selected_index` 从 0 开始。显式执行仍只发送首段，单项预检保留。见 [`test_lite_chains_only_interchangeable_free_space_moves`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-18 · Lite v125**　过去由主模型逐条循环，失败时反复搜索备选腕姿，已有可用路线也可能继续穷举。现可按意愿排序提交 `move_both` 参数字典、多段路径或 `preview_transport` 参数字典。复用各预检的载荷、起点、抓取几何和本轮预算。命中时返回从零计的 `selected_index` 与 `preview`，默认给出 `next_move`。只有显式 `execute=True` 才按原始首段与 `milestones` 调用一次 `move_both`，结果见 `motion`。没有选中时查看 `failure`、`skipped`、可选的 `ik_advice` 或预算中断的 `untested_from`。
- **回归约束**　只复用本批已证明独立的单臂路径失败，另一手的参数改变可消除双臂碰撞。重新提供有效抓点后仍允许入位，预计不到位或执行失败不继续派发。见 [`test_batch_changes_only_the_failed_arm_when_proven_local`](GCWM/tests/test_solve_moves.py)、[`test_batch_no_pruning_from_coupled_check_or_reason_text`](GCWM/tests/test_solve_moves.py)、[`test_batch_rechecks_grasp_and_executes_only_selected_first_leg`](GCWM/tests/test_solve_moves.py)、[`test_batch_never_falls_through_after_execution_failure`](GCWM/tests/test_solve_moves.py)、[`test_batch_preserves_existing_cell_budget_and_action_count`](GCWM/tests/test_solve_moves.py)。

- **输入一致性**　当前候选的坐标只读取一次，按同一份数值预检和派发。见 [`test_batch_uses_same_coordinates_for_preview_and_dispatch`](GCWM/tests/test_solve_moves.py)。

<a id="robo-solve_transport"></a>

### `robo.solve_transport`

`robo.solve_transport(name: str, arm: str, *, approach, carry, retreat, held_span_mm=None, gap_mm=None, receiver_grasp_zone=None, allow_transfer=True, allow_stage=True) -> dict`

- **2026-12-22 · Lite v127 Bug 修复**　比较期间不写入候选落位意图，排序后只登记选定的搬运方案。见 [`test_ranking_can_reject_a_passed_route_without_changing_prior_plan`](GCWM/tests/test_transport_intent.py)。

- **2026-12-22 · Lite v126**　候选按末段可达性安排试算顺序。整条路径通过后比较预测落点误差和动作成本，保留其他可行项。见 [`test_solver_prefers_more_accurate_full_route_and_retains_other_valid_options`](GCWM/tests/test_delivery_lookahead.py)、[`test_receiver_ik_orders_candidates_without_filtering_or_replacing_path_check`](GCWM/tests/test_delivery_lookahead.py)。

- **2026-12-21 · Lite v126 · 默认展示**　打印整体结果时只列出可行路线名称，保留推荐、首步、成本及警告。索引 `r['plans'][mode]`、导出 JSON 均含完整路径。见 [`test_route_catalogue_print_is_short_but_index_and_json_stay_complete`](GCWM/tests/test_lite_display.py)。

- **2026-12-21 · Lite v126**　此前需手写第二只手的完整路线。新增只读求解，输入原手从抓取经起提至最终落位、撤离的完整方案。按同一物体目标比较 `direct` 原手直送、`transfer` 空中交接、`stage` 桌面放下重抓。按需传入原位第二抓区的两点和误差或均匀段轴线、宽度和误差。保护盒只用于几何投影与避障。动态回包解释三种方案，固定前缀不变。
- **回归约束**　只比较整条预检通过的路线，未测和受阻分别报告。只返回建议和可重放参数，保留抓持、支撑与放手的实际检查。见 [`test_solve_transport_compares_same_object_endpoint`](GCWM/tests/test_transport_solver.py)、[`test_solver_never_invents_second_grasp_or_changes_fixed_prompt`](GCWM/tests/test_transport_solver.py)。

<a id="robo-preview_transport"></a>

### `robo.preview_transport`

`robo.preview_transport(name: str, arm: str, *, held_span_mm=None, approach, carry, retreat=None, next_approach=None, gap_mm=None, relative_to=None, overlay=None) -> dict`

- **2026-12-23 · Lite v127**　批量比较时依据实际失败阶段给建议，区分共同起点冲突、抬升和后续路段。起点冲突本身不剔除其他路线。见 [`test_transport_comparison_does_not_redirect_failed_lift_to_destination`](GCWM/tests/test_failed_prefix.py)。

- **2026-12-23 · Lite v127**　图片与生成候选的 `goal_preview` 独立留存。运动后撤下旧自动图，显式索取的旧图注明历史时点。同物同手已有可行替代时撤下原失败图。见 [`test_forecast_keeps_original_candidate_after_later_search`](GCWM/tests/test_forecast_delivery.py)、[`test_motion_drops_automatic_forecast_but_dates_manual_one`](GCWM/tests/test_forecast_delivery.py)、[`test_passed_delivery_retires_earlier_auto_goal`](GCWM/tests/test_forecast_delivery.py)。

- **2026-12-22 · Lite v127 Bug 修复**　带参照的失败方案仍可看投影，标记 `intent_saved=False`。首次通过的完整搬运若和多视角高度证据有冲突，另报 `height_check`。单手方案可按原目标试算其他抓角，`wrist_option.plan` 保留可复查的参数。由近前同方向试探延伸的终点、从局部形状推测的抓面均标为假设，不授权执行。见 [`test_public_replay_candidate_preserves_partial_scope_and_live_state`](GCWM/tests/test_grasp_angles.py)。

- **2026-12-22 · Lite v127**　带撤手的单手搬运若提前失败，每轮每手最多自动独立估算一次关键点逆解。`goal_preview` 只反映指定方案的预估，保留原始路径结论。落位超差时按需附一张头图投影，`overlay=True` 可主动请求，`False` 关闭附图。局部失败不证明目标无解。见 [`test_endpoints_survive_early_collision_and_filtered_output`](GCWM/tests/test_placement_preview.py)、[`test_rgb_overlay_marks_only_the_outlines_and_legend`](GCWM/tests/test_goal_overlay.py)。
- **2026-12-22 · Lite v127**　可传 `relative_to` 指定已登记的参照物。路点仍使用世界坐标，图谱另存相对落位意图。参照物平移或偏航后刷新计划，证据失效时撤回旧目标坐标。不会更新真实物体位置、替用户修改动作或新增拦截。见 [`test_relative_goal_tracks_3d_orientation_and_keeps_observations_separate`](GCWM/tests/test_relative_goal.py)、[`test_destination_update_moves_intent_without_moving_source`](GCWM/tests/test_placement_preview.py)。

- **2026-12-22 · Lite v126**　同一目标下，接近或试提通过后仍提示未解决的后续路线。完成整链预检、换目标或几何失效时更新。抓取质量单列提示。见 [`test_delivery_failure_survives_passing_lift_then_pickup_but_clears_on_complete_pass`](GCWM/tests/test_delivery_lookahead.py)。

- **2026-12-21 · v126**　抓取前仍可通过 `next_approach` 预演两段搬运。若已抓取并登记载荷，使用 [transfer 的 plan 阶段](#robo-transfer) 从当前双臂状态开始，避免重演取物。两条路径共用接收、换手和放置几何检查。

- **2026-12-21 · Lite v126 · 交接比较**　原先汇总可能引用展示区外的成功候选。完整交接通过组优先可见，按物体、交出手及范围区分接收方未测、未完成和通过。保留同轮预检原编号与最近失败编号，另一只手的候选不撤销本手提示。见 [交接对照](GCWM/tests/test_transport_comparison.py)。

- **2026-12-21 · Lite v126**　跨侧搬运受阻时也提示可选的 [三方案比较](#robo-solve_transport)。旧参数及路径判定沿用原实现。

- **2026-12-20 · Lite v126 · 决策反馈**　按物体、操作手和检查范围汇总候选。仅比较同范围的目标点数。区分首段、接收手接近与完整交接，几何通过不代表真实接稳。见 [`test_complete_chain_comparison_retains_first_leg_without_ranking_it_first`](GCWM/tests/test_lite_transport_options.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　交接可能性统一显示在 `handoff_hint`，注明接收手路线未经验证。模拟抓起后将载荷本身填为接触障碍时，错误指出搬运段和载荷身份。依然拒绝无效接触，合法单臂搬运仍可用。见 [`test_preview_explains_invalid_carried_contact_without_permitting_it`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-20 · Lite v126**　交接建议按物体去重，单元异常或建议未送达时仍允许后续提示。预检结果与执行权限不变。见 [`test_undelivered_exchange_hint_does_not_consume_future_notice`](GCWM/tests/test_relay_preview.py)。

- **2026-12-20 · Lite v126**　原有列表式 `next_approach` 仍只检查下一次接近。字典式可给出 `mode`、`held_span_mm`、`approach`、`carry` 与 `retreat`，分别预演 `transfer` 空中交接或 `stage` 放下后重抓。扫宽估计只提示，几何通过不证明接稳。见 [`test_project_complete_relay`](GCWM/tests/test_relay_preview.py)。

- **2026-12-18 · Lite v125 Bug 修复**　搬运候选沿用单轮预检摘要与纯运动学计算复用。改动几何描述后重新统计，保留原预检及执行条件。见 [`test_transport_diagnosis_drops_checks_before_scene_change`](GCWM/tests/test_lite_candidate_feedback.py)。

- **2026-12-18 · Lite v125 Bug 修复**　省略 `retreat` 与显式传入 `None` 都只检查到搬运终点。`scope="through_carry"`、`release_checked=False` 和 `retreat_checked=False` 标明范围，不推断已经松爪或撤离。给定撤离段时仍检查释放、撤离和可选的下一次接近。`next_approach` 仍需提供撤离段。简版固定指南保留显式填写撤离段的原写法，完整 API 和运行时签名显示默认值。见 [`test_transport_omitted_retreat_is_a_staging_preview`](GCWM/tests/test_transport_preview.py)、[`test_staging_preview_cannot_skip_to_next_approach`](GCWM/tests/test_transport_preview.py)。

- **2026-12-18 · Lite v125 提示**　原示例中的裸位姿容易被当成完整段。新示例从单臂字典组装双臂段，接触例外放在段上，`retreat=None` 仅检查到搬运结束。两侧独立测试，接口仍拒绝缺少任一侧的段。见 [`test_lite_transport_example_checks_release_and_retreat`](GCWM/tests/test_lite_api_examples.py)。

- **2026-12-18 · Lite v125 Bug 修复**　手写方案低估指尖沿程扫宽时可返回 `sweep_warning`，说明截面假设、申报宽度、估算扫宽、入位开度及差额。缺少相容的截面信息时不猜测。该提示不改变可行性、选择顺序或执行权限。见 [`test_lite_sweep_warning_preserves_feasibility_and_reaches_filtered_output`](GCWM/tests/test_sweep_advice.py)。

- **2026-12-18 · Lite v125 完整搬运**　抓点可用但后续受阻时，工具在同轮剩余预算内最多再验证三条备选整线。满足五个阶段后才提供 `conditional_route`，明确起提支撑假设、物心偏移和偏航变化。保留原返回值、原保护盒及容差。只有沿竖直方向离开下方支撑时才考虑首段接触，不能覆盖侧碰。见 [`test_full_transport_suggestion_is_conditional_and_replayable`](GCWM/tests/test_transport_search.py)、[`test_no_contact_suggestion_for_unrelated_or_nonseparating_hits`](GCWM/tests/test_transport_search.py)、[`test_transport_search_does_not_drop_paired_moves_or_overspend`](GCWM/tests/test_transport_search.py)。

- **2026-12-18 · Lite v125**　同轮未找到可行搬运且两段入位或闭爪有几何冲突时，Python 工具可在剩余预算内追加最多四次预检，回传至多两个 `grasp_candidates`。须分清 `through_simulated_close` 和 `transport_feasible`。后续受阻时标明原因，不自动豁免支撑接触，不增加入位权限。见 [`test_lite_offers_scoped_replayable_grasps_without_authorizing_motion`](GCWM/tests/test_automatic_grasps.py)、[`test_partial_offer_keeps_blocked_carry_and_original_contact`](GCWM/tests/test_automatic_grasps.py)、[`test_automatic_staging_offer_does_not_claim_release`](GCWM/tests/test_automatic_grasps.py)。

- **2026-12-17 · v125**　抓取段失败时同时保留结构化几何原因和原文本，预测夹持跨度与入位宽度分列。随后的搬运碰撞仍归其实际阶段。见 [`test_lite_transport_failure_reaches_memory_without_creating_live_evidence`](GCWM/tests/test_grasp_constraints.py)。

- **2026-12-17 · Lite v125 Bug 修复**　抓取段的轻微触边提示随阶段及段号返回。整条路线仍检查抓宽、载荷和碰撞，几何通过不证明已经抓稳。见 [`test_lite_transport_keeps_pad_advice_on_projected_approach`](GCWM/tests/test_transport_preview.py)。
- **2026-12-17 · v125 修复**　旧 `gap_mm` 容易混淆入位和抓持。`held_span_mm` 指接触点间距，接近段独立指定更宽的 `entry_gap_mm`。兼容原名，禁止同层重复指定。见 [`test_transport_aliases_reuse_exact_entry_across_spellings`](GCWM/tests/test_v125_gap_aliases.py)、[`test_held_span_cannot_replace_entry_clearance_or_change_evidence`](GCWM/tests/test_v125_gap_aliases.py)。

- **2026-12-16 · v122 迭代 17**　同一手在同一物理与几何状态下，若先前接近被另一活动目标挡住，之后搬运通过但没有验下一次接近，图谱在工具回包中提示一次，避免模型筛选打印字段时丢掉检查范围。只提醒，不授予动作权限。见 [`test_followup_notice_requires_current_related_blocker`](GCWM/tests/test_strategy_memory.py)。

- **2026-12-16 · v122 迭代 17**　`next_approach` 原先只接受另一臂的下一次接近。模拟松开并撤手后，同一臂也可检查后续接近，仍以预测落点的物体盒做碰撞检查。撤离可行后返回 `next_approach_checked`，并在图谱和审计记录是否尝试了该阶段。需结合 `failed_stage` 读结果，不推断下一次抓取和带载搬运。保留占用、未释放、双臂互碰限制。见 [`test_next_approach_with_released_hand_checks_relocated_box`](GCWM/tests/test_strategy_memory.py)、[`test_paired_next_approach_cannot_hide_occupied_hand`](GCWM/tests/test_transport_preview.py)。

- **2026-12-16 · v122 迭代 13**　若首次携物即在起点碰到另一保护盒，核对原始两盒，区分登记尺寸已重叠和仅安全余量相交。前者报告三轴实际交集。保留原始碰撞、失败阶段和拒绝结果，不对途中受阻给出起点建议。见 [`test_transport_diagnoses_existing_box_overlap_at_pickup`](GCWM/tests/test_transport_preview.py)、[`test_transport_reports_first_blocked_sweep`](GCWM/tests/test_transport_preview.py)。

- **2026-12-16 · v122 迭代 12**　若未显式指定预检目标而搬运对象在当前目标引用之外，保留该物体的几何结果，不归给旧目标。见 [`test_off_goal_transport_keeps_actual_subject_and_preview_result`](GCWM/tests/test_pickup_scope.py)。

**2026-12-16 · v122 · 迭代 10**　试算载荷从抓取处的世界盒建立刚性关系，按八角点覆盖扫掠。桌面、另一只手、另一载荷和静态障碍均按同一姿态检查。[`test_midsegment_loaded_sweep_and_protected_box`](GCWM/tests/test_world_payload_sweep.py)、[`test_both_payload_frames_matter_for_mutual_overlap`](GCWM/tests/test_world_payload_sweep.py)。

- **2026-12-16 · v122 迭代 3**　原闭合预检以两个指垫中心代替实际接触位置，斜向抓薄件时会误拦。末段通过双点抓取校验后，保留两点在指垫上的深度和横向位置，按假设持物夹距投到两指面，原标点与投影点都要落在旧盒容差内。持物夹距与闭合轴上的测量跨度不一致时单独提示。无标点和面带模式沿用保守检查。起升段触桌仍拒绝，只在起点贴桌且目标升高时提示复核支撑。见 [`test_transport_uses_validated_pad_depth_without_moving_or_growing_box`](GCWM/tests/test_transport_preview.py)、[`test_transport_rejects_held_span_inconsistent_with_measured_contacts`](GCWM/tests/test_transport_preview.py)、[`test_transport_checks_both_marks_against_raw_box`](GCWM/tests/test_transport_preview.py)、[`test_table_lift_hint_is_not_a_contact_exception`](GCWM/tests/test_transport_preview.py)。

- **2026-12-16 · v122**　过去试算到中间操作位也要假设释放。现在显式传 `retreat=None` 可只检查接近、假设闭爪和带载搬运。返回 `scope=through_carry`、`release_checked=False` 和 `retreat_checked=False`，没有 `predicted_box`，不可同时指定 `next_approach`。提供实际 `retreat` 则沿用完整检查。见 [`test_staging_checks_transport_without_release`](GCWM/tests/test_strategy_memory.py)、[`test_staging_retains_collision_and_rejects_implicit_release`](GCWM/tests/test_strategy_memory.py)。

输入单件保护盒名称、工作手、假设的夹持宽度和各阶段的 `preview_routes` 格式分段，每阶段 1–4 段。用副本投影闭爪、载荷、放置和全开，检查撤手及可选的另一手接近。读 `stages`、`failed_stage`、`failed_segment` 和 `reason`。通过时读 `predicted_box`。仍需在实际动作中确认接触、支撑和释放。

**v120 Bug 修复**　先对真实接近段应用和普通路线相同的抓取几何、松爪和插入检查。整条预检通过后，只有起点与首段完全一致的预接近可以复用，避免再调用一次 `preview_routes`。后段失败、改变开度或场景后不可复用。假设抓持不能充当实际闭爪或松爪证据。见 [`test_transport_checked_approach_needs_no_duplicate_preview`](GCWM/tests/test_transport_preview.py)、[`test_transport_refuses_sized_approach_without_entry_geometry`](GCWM/tests/test_transport_preview.py)、[`test_transport_reuses_only_current_exact_waypoint_of_a_passing_chain`](GCWM/tests/test_transport_preview.py)。

**回归约束**　双手镜像可用，首个阻塞点即停止，不改场景或授权。见 [`test_transport_projects_both_support_changes_without_authorizing_motion`](GCWM/tests/test_transport_preview.py) 和 [`test_transport_rechecks_next_arm_from_projected_retreat`](GCWM/tests/test_transport_preview.py)。

## v119 · 2026-12-15 · Slide 贴面平移

新增高阶技能 Slide，支持 `push` 和 `pull`。公开接口签名不变。技能参数和调用顺序见[通用技能库](GENERAL_SKILL_LIBRARY.md#slide-on-a-flat-support)。

**v119 Bug 修复**　此前手部路径通过即可执行，移动中的物体可能扫到对侧手臂或载荷，接触许可也不能说明手指够得到目标。现在从指定手指接触的贴面动作识别 Slide，统一核对路径、接触范围及上次位移。动作摘要新增 `slide`，有测量时给出 `travel_mm` 和 `yaw_deg`。固定提示保持原样。

**v119 追加修复 · 2026-12-15**　同次接触内按累计姿态更新范围，核对双臂与物体沿程的相对位置。复测必须有本次动作后的独立视觉依据。保留原接口签名和固定提示。

**回归约束**　空手推拉时仅允许指定目标与手指接触。物体平移范围和手部路径单独检查。试移后根据图像核实位移和偏转。见 [`test_slide_guides_supported_push_and_pull_with_a_visual_trial`](GCWM/tests/test_play.py) 和 [`test_slide_only_allows_contact_with_the_chosen_object`](GCWM/tests/test_slide_motion.py)。

## v118 · 2026-12-14 · 减少观察往返，复用撤离证据

**2026-12-15 · v118 Bug 修复**　修正持物转腕、空手恢复、试提复核、插入预检与附加观察点格式。固定 Prompt 和公开方法签名保持不变。分格装箱的评分修订单列在[评分变更记录](../../../../CustomBenchmark/SCORING_CHANGELOG.md)。

公开接口签名不变。允许在最后一个动作后用现有 `robo.show` 选择随总览一起送达的原图。复用已核验的撤离记录，区分空爪推送和持物插入。预检不自动下发动作，验收继续使用原有精度与接触要求。

**v118 Bug 修复**　修正分段直退和显式保持腕姿的误拦。单段、整条路线预检与实动共用撤离方向和姿态判断。只有实际反馈能结束支撑保护。固定 Prompt、接口签名和几何容差不变。

**v118 Bug 修复 · 追加**　长撤离失败时搜索短直退备选，提前检查释放证据，允许满足连续性要求的长行程配合在当前工作位置复核。原始请求不会被替换。详见下列受影响的接口和对应回归用例。

**v118 Bug 修复 · 撤离推荐与接触提示图**　将本轮仍有效的短退建议放到 Python 回包中。接触标记与已知入口不符时，可附当前帧的预测区域图。两者都需要模型自行核对，保留原有预检结果、执行保护和固定 Prompt。

## v117 · 2026-12-14 · 距离验收、释放后复核与测量复用

公开方法签名不变。对明确的间距要求，审核器引用当前端点实测，主机核对误差和边界。普通放置保留图像验收。策略不访问评分数据。

## v116 · 2026-12-14 · 撤手、连续预检与终态复核

公开签名保持不变。预检只返回可用参数，执行仍由策略发起。已验证的分段释放在实测撤离后结束旧支撑检查。审核可以标记必须保持到结束的手部状态。各入口的行为和测试见下文。

## v115 · 2026-12-13 · 夹爪包络、浅抓、入位诊断与放置取景

公开调用签名保持不变。通用执行层按反馈类型选择夹爪外包络，沿用原分段尺寸和安全边距。影响单臂、双臂、等待、回零、交接、插入、观察腕初筛与布局预检。详见 [移动](#robo-move_to)、[浅抓](#robo-grasp_check)、[单段诊断](#robo-preview_both) 和 [对中复检](#robo-preview_routes)。

相同开度下，命令反馈及未知来源仍用保守包络。实测反馈覆盖整个开合行程，不能穿越更靠近的障碍。

放置时优先使用头图和工作腕图。仅精细操作缺少关键视野时才建议移动另一只手，且该手必须空载、未分配任务。见 [接触核验](#robo-contact_check) 和 [观察规划](#robo-contact_view)。

## v114 Bug 修复记录 · 2026-12-13

| 关联接口 | 触发条件与原行为 | 修复后的边界 | 正常对照 |
| --- | --- | --- | --- |
| [抓取](#robo-grasp_check) · [入位](#robo-move_to) · [路线](#robo-preview_routes) | 先移动再用 OPEN 收窄至 25 mm，文字确认后还能闭爪。定宽入位漏传几何时先动 14 步 | 未核实的收窄和闭爪均 0 步。货架重建中漏传几何的进架从 27 步变为 0 步 | 小件给出有效几何时 25 mm 可用。先在空中预张再按核实的路线入位仍可用 |
| [普通放置](#robo-contact_check) · [等待](#robo-wait) | 复核失败，等待或移动另一臂会使夹爪从 40% 继续开到 100% | 立即撤销控制器和保持指令中的剩余张爪目标，后续帧保持 40% | 无失败的行程照常完成 |
| [重发开度](#robo-set_gripper) | 暂停后重发同一目标沿用旧授权 | 新证据通过前，单手与双手重发都不推进 | 复测通过后可重新张开 |
| [剩余行程](#robo-wait) | 实测 40%、目标 42% 时，容差提前清掉未完成状态 | 失败后保持 40%，即使余量只有 2 个百分点也要撤销 | 无争议时可完成剩余行程 |
| [复核与记忆](#review-owner) | 左手持物滑移，右手执行目标 2，失败错误写入 2 | 本次复核与写入均归左手闭爪绑定的 1。绑定不可靠或冲突时不写入 | 同一目标只记录一次，无滑移不产生额外失败 |
| [同位重测](#robo-move_to) · [闭爪授权](#robo-grasp_check) | 已确认的抓取在同位收到冲突几何，入位拒绝后下一轮仍能闭爪 4 步。普通全开手甚至能直接闭爪 5 步 | 同位冲突逐手撤销授权并要求有效新几何，两类错误闭爪均为 0 步 | 保留异位、其他腕姿、不可达和单纯预检的有效证据。补测通过可恢复 |
| [接口记录检查](GCWM/tests/test_api_changelog.py) | 只解析三级标题，遗漏 4 个内部机制中的 8 条引用，涉及 6 个只在内部记录中出现的测试 | 三级和四级逐节核对回归约束、测试文件与函数 | 公开签名仍只与三级标题对应 |
| [多项检查同时失败](#robo-move_both) · [抓取](#robo-grasp_check) | 本手收窄、对侧夹距错误或对侧不可达先返回，掩盖同位测量矛盾，6 组各误闭爪 4 步 | 执行入口先逐手核对显式测量，6 组均为 0 步 | 只改变拟议夹距、对侧单独失败时保留本手有效授权 |
| [重复目标](#robo-move_to) | 到位有偏差时，坐标转为 `float32` 后未识别同一请求，两组各误闭爪 4 步 | 分开比较原请求坐标与角度，仅容纳数值表示误差，两组均为 0 步 | 保留实际端点和腕姿核对，真正换目标或调姿不误撤销 |
| [动作回包](#robo-state) · [开度判断](#robo-set_gripper) | 张到 80 mm 后回包丢失，旧缓存仍为 52 mm，再指定 58 mm 时误收窄 2 步 | 动作可能执行后清除过期状态，下一次判断前成功刷新。历史查询不覆盖最新反馈，左右手均为 0 步 | 允许继续张到 85 mm |
| [等价腕姿](#robo-move_to) | 到位有偏差时，同一旋转用不同角度表示，超深复测后仍误闭爪 4 步 | 用旋转矩阵核对请求，等价姿态下失效的授权不再沿用 | 真实改变腕姿的候选不撤销当前有效授权 |

**修复过程中的反例**　把最终夹持位置的对中要求直接套在空中预接近点上，曾使插销场景四条候选中的通过数从三条降到一条。现在仅在整条预检通过、首段匹配且两接触点均在指尖之外时允许空中偏置。最终入位复算夹距和深度，局部纠偏仍以原接触点为准。原四条恢复为三条通过，搭架的不可达和碰撞预警保留。

## 按接口查找

| 范围 | 接口 |
| --- | --- |
| 抓取与释放 | [`move_to`](#robo-move_to) · [`move_both`](#robo-move_both) · [`set_gripper`](#robo-set_gripper) · [`grasp_check`](#robo-grasp_check) · [`contact_check`](#robo-contact_check) · [`wait`](#robo-wait) · [`hold`](#robo-hold) · [`transfer`](#robo-transfer) · [`handoff`](#robo-handoff) |
| 预检、布局与回零 | [`solve_moves`](#robo-solve_moves) · [`preview_both`](#robo-preview_both) · [`preview_routes`](#robo-preview_routes) · [`preview_transport`](#robo-preview_transport) · [`preview_layouts`](#robo-preview_layouts) · [`preview_focus`](#robo-preview_focus) · [`preview_history`](#robo-preview_history) · [`preview_home`](#robo-preview_home) · [`home`](#robo-home) |
| 接触测量与插入 | [`measure_candidates`](#robo-measure_candidates) · [`contact_view`](#robo-contact_view) · [`approach_gap`](#robo-approach_gap) · [`held_tip`](#robo-held_tip) · [`insert`](#robo-insert) |
| 场景与负载 | [`objects`](#robo-objects) · [`memory`](#robo-memory) · [`scene`](#robo-scene) · [`protect`](#robo-protect) · [`unprotect`](#robo-unprotect) · [`payload`](#robo-payload) · [`payload_world`](#robo-payload_world) · [`clear_payload`](#robo-clear_payload) |
| 观测与定位 | [`task`](#robo-task) · [`state`](#robo-state) · [`demo`](#robo-demo) · [`image`](#robo-image) · [`show`](#robo-show) · [`artifact`](#robo-artifact) · [`sim_frames`](#robo-sim_frames) · [`inspect_views`](#robo-inspect_views) · [`intrinsics`](#robo-intrinsics) · [`camera_meta`](#robo-camera_meta) · [`segment`](#robo-segment) · [`locate`](#robo-locate) · [`back_project`](#robo-back_project) · [`project`](#robo-project) · [`intersect_plane`](#robo-intersect_plane) · [`triangulate`](#robo-triangulate) · [`check_projection`](#robo-check_projection) |
| 计划与验收 | [`plan.set_goal`](#plan-set_goal) · [`plan.add_milestone`](#plan-add_milestone) · [`plan.show`](#plan-show) · [`plan.set_next`](#plan-set_next) · [`plan.revise`](#plan-revise) · [`plan.recheck`](#plan-recheck) · [`plan.mark`](#plan-mark) · [`verify.check`](#verify-check) · [`verify.check_result`](#verify-check_result) · [`verify.recent`](#verify-recent) |
| 工具调用 | [`python`](#python) · [`finish`](#finish) · [`give_up`](#give_up) |

**维护检查**　在 `GCWM/` 下运行 `python -m pytest tests/test_api_changelog.py -q`，对照实际入口、签名、回归约束和引用的测试。仅靠签名无法发现共享执行分支的行为变化。改动夹爪控制、抓取几何或里程碑归属时，把受影响入口的正反例一起跑，再执行全套测试。

**v114 修复 · 2026-12-13**　公开接口签名检查覆盖三级标题，引用检查同时覆盖三级和四级标题。每节独立检查，坏链接不能被同节正确链接掩盖。对应测试见 [四级标题错误函数及文件路径](GCWM/tests/test_api_changelog.py)。

**v114 追加修复 · 2026-12-13**　仅检查存在的链接会漏掉整节缺失。现在逐一核对四项内部机制名称并拒绝重复。新增或调整内部机制时同步维护测试中的 `INTERNAL_MECHANISMS`。[整节删除、改名及重复检查](GCWM/tests/test_api_changelog.py)。

<a id="review-owner"></a>

## 执行复核与失败记忆

下列四项为内部实现，负责连接公开调用、复核和失败记录。

#### `MilestoneRecorder.bind_action`

- **2026-12-14 · v116** 此前只核对当前动作归属。现按已验收终态分别监测双手的实测开度或关节角，动作、等待都能触发。失效时保留原有工作手的目标，避免把撤销验收算成新动作。[`test_expired_end_state_does_not_claim_a_hand_in_a_shared_motion`](GCWM/tests/test_maintained_outcomes.py)。

- **2026-12-17 · Lite v125 精简校验**　省略映射时优先选择有效当前目标，再选唯一活动或唯一未完成目标。显式映射只记录有效运动臂的未完成 ID，不明归属留空。标准版仍严格校验。见 [`test_lite_partial_milestones_match_graph_and_motion`](GCWM/tests/test_auto_action_checks.py)、[`test_lite_pair_uses_selected_or_unique_goal_without_approving`](GCWM/tests/test_auto_action_checks.py)。

- **v109** 在运动下发时冻结目标。双臂同时运动且有多个活动目标时必须显式按手映射，仅传运动手的未完成 ID。共同目标合并为一次检查，只读调用不绑定。
- **回归约束** 映射无效须在动作前拒绝，同一目标只记一次。[`test_invalid_mapping_cannot_start_motion`](GCWM/tests/test_auto_action_checks.py)、[`test_shared_motion_has_one_record_and_still_requires_verification`](GCWM/tests/test_auto_action_checks.py)。

#### `reviewed_plan`

- **2026-12-15 · v118 Bug 修复**　以前仅靠夹距变化容易漏掉绕夹点转动。首次试提时，若工作腕图显示近端稳定而远端明显移位，则暂停本轮后续动作。复核归属实际闭爪手，复用已有图像，不据此确认掉件。[`test_visual_lift_pause_includes_existing_images_and_preserves_owner`](GCWM/tests/test_lift_review.py)。

- **v113** 同步明确失败的 ID 优先，其次采用实际执行动作绑定的唯一 ID。归属不明时只给建议。
- **v114 修复 · 2026-12-13** `changed_grasp` 将发生变化的手及对应闭爪步号传给 `Ledger.commit`。滑移手本步有动作时沿用动作绑定，静止持物手则追溯该手本次抓持的闭爪记录。与另一个明确失败冲突、来源缺失或多个 ID 不一致时保留暂停原因，不写入任一目标。
- **回归约束** 左手持物滑移不得算给右手，另一臂同时失败时不得强选其一。[`test_passive_hand_change_binds_review_and_memory_to_closure`](GCWM/tests/test_review_owner.py)、[`test_simultaneous_motion_failure_and_opposite_slip_preserve_pause_but_no_owner`](GCWM/tests/test_review_owner.py)。

#### `FailedApproaches.remember`

- **v0.9** 以本局里程碑 ID 隔离已观察到的失败，写入 `harness/failed_approaches.json`。按 `repeat_of` 或相同方法与重试条件归并，保存首次步号、最近步号、证据和次数。
- **v107–v108** 执行复核和放弃审核可读取跨轮预检记录，预测受阻不能单独作为真实失败。
- **v113–v114** 复核读取与结果写回使用同一归属逻辑。两个变化的手共享同一目标时可归并，来源不可靠则不写。
- **回归约束** 不跨目标召回，也不在闭爪来源缺失时写入。[`test_slip_is_saved_and_recalled_only_for_the_acting_arm`](GCWM/tests/test_review_owner.py)、[`test_passive_slip_with_unreliable_closure_is_unassigned`](GCWM/tests/test_review_owner.py)。

#### `run_openai_agent`

- **2026-12-23 · Lite v127**　预测说明与图片共同回收。自动预想图不打断同一条回复中后续的 Python 调用，保留数值。见 [`test_forecast_caption_is_retired_with_image`](GCWM/tests/test_forecast_delivery.py)、[`test_auto_forecast_never_skips_queued_python`](GCWM/tests/test_forecast_delivery.py)。

- **2026-12-23 · Lite v127**　环境截断后不再发下一轮请求。宿主先原子保存终态，再归档诊断，取消且没有真实判定时成功字段保留为空。见 [`test_terminal_observation_needs_no_followup_request`](GCWM/tests/test_recorded_view_runtime.py)、[`test_first_record_precedes_archive_and_archive_failure_is_not_a_verdict`](GCWM/tests/test_episode_result.py)。

- **2026-12-22 · Lite v127**　同一消息中同一步完全相同的里程碑图共享一份像素，分别保留里程碑记录和标题。清理历史时优先回收已选定并测量的候选图，不另设到期轮数。见 [`test_identical_checkpoint_pixels_keep_separate_milestones`](GCWM/tests/test_lite_image_reuse.py)、[`test_capacity_cut_prefers_pending_evidence_to_measured_picker`](GCWM/tests/test_lite_image_reuse.py)。

- **2026-12-21 · Lite v126 · 决策展示**　Python 原始返回、图谱、执行权限及固定 Prompt 不变。完整的默认打印按阶段、目的和同轮来源精简，独立的 JSON 导出和未识别的结果不参与这四类重排。见 [显示集成测试](GCWM/tests/test_lite_decision_display.py)。
- **动作与测量**　`insert` 区分预测和实际步数，`contact_check` 并列显示接触和入座，`grasp_check` 闭爪后突出复核状态。轮廓测量去掉恒真标志，保留误差、判断条件及不同关系间的警告。见 [`test_actual_order_and_scope_reach_the_model`](GCWM/tests/test_lite_decision_display.py)、[`test_axis_pass_cannot_hide_a_full_boundary_warning`](GCWM/tests/test_lite_decision_display.py)。
- **验收与预检**　`verify.check` 的接受决定不替代证据来源，复测警告只引用本条回包内完全相同的通知。全失败预检按索引合并相同原因，候选差异、部分通过、未检范围及可执行动作保留。摘要中的最后失败与最后结果分开。见 [`test_self_report_warning_is_not_a_second_approval`](GCWM/tests/test_lite_decision_display.py)、[`test_same_goal_conflicting_review_and_new_measurement_survive`](GCWM/tests/test_lite_decision_display.py)、[`test_route_indices_and_collision_differences_stay_exact`](GCWM/tests/test_lite_preview_display.py)、[`test_history_retains_old_failure_and_wire_motion_units`](GCWM/tests/test_lite_decision_display.py)。
- **2026-12-21 · Lite v126 · 回包**　保留全部接口与签名。缩短 `preview_grasps`、`preview_routes`、`preview_transport`、`preview_layouts`、`grasp_check`、`measure_candidates` 的按需说明。Lite 模型仅在本次可见上下文已有完整文档时收到引用。请求清单的 `tool_edits` 以原消息字符区间和替换文字记录差异，重放时从尾向前应用。见 [`test_docs_reappear_when_the_first_copy_expires_and_replay_is_exact`](GCWM/tests/test_lite_display.py)。
- **回归约束**　`state` 中的任务只引用已显示的相同文本，`move_to`、`move_both` 保留非空诊断和不同的分臂状态，`locate` 保留缺测结果。候选参数和不同的碰撞数值不合并。见 [`test_state_references_exact_visible_task_only`](GCWM/tests/test_lite_display.py)、[`test_nonempty_diagnostics_and_disagreeing_counts_survive`](GCWM/tests/test_lite_display.py)、[`test_missing_masks_keep_negative_evidence`](GCWM/tests/test_lite_display.py)、[`test_plain_failures_keep_all_parameters_residuals_and_arm_identity`](GCWM/tests/test_lite_display.py)。

- **2026-12-19 · Lite v126 Bug 修复**　常规 HTTP 入口按同机用户、网关地址、模型及凭据隔离短时限流状态。429 后错峰，默认过载窗口内最多同时 5 路，`GCWM_OVERLOAD_CONCURRENCY=0` 关闭共享调度。优先遵守 `Retry-After`，无明确要求时第三次起可根据后发请求成功提早结束长退避。正常期不额外排队，不更换模型或修改消息。见 [`test_lite_retry_after_resends_identical_body_and_reports_header`](GCWM/tests/test_gateway_pacing.py)、[`test_lite_long_backoff_yields_only_after_third_429`](GCWM/tests/test_gateway_pacing.py)、[`test_lite_queue_cannot_outlive_deadline`](GCWM/tests/test_gateway_pacing.py)。

- **2026-12-18 · Lite v125 历史回查**　早期摘要难以定位旧决策，旧字典也不会随归档增长。现在按轮次标记策略、测量与验收代码和历史预检反馈，提示重新读取最新文件。代码索引只提供查找线索。当前间距沿用账本的目标、端点、精度和冲突检查，路线统计只取当前几何。最近 9 轮和阶段内固定前缀保留。见 [`test_recall_latest_archive_matches_live_python_and_frozen_prefix`](GCWM/tests/test_lite_recall.py)、[`test_recall_code_refs_are_bounded_not_claims_or_replacement_strategy`](GCWM/tests/test_lite_recall.py)、[`test_recall_only_keeps_current_trials_and_preserves_the_archive_pointer`](GCWM/tests/test_lite_recall.py)、[`test_recall_drops_prior_fit_after_dispute_or_motion`](GCWM/tests/test_lite_recall.py)。

- **2026-12-18 · Lite v125**　`lite_milestone_reviews` 限定每局可发起的独立关键目标验收次数。Lite 部署默认值由 3 改为 0，未配置也关闭，保留本地自验。显式启用时每个目标最多一次，不附主模型结论。仅同端点的有效新测量或实际状态变化可替代原反证。见 [`test_lite_deployment_keeps_independent_checks_opt_in`](GCWM/tests/test_lite_milestone_review.py)、[`test_zero_limit_leaves_the_single_actor_path_unchanged`](GCWM/tests/test_lite_milestone_review.py)、[`test_only_positive_critical_after_local_checks_and_capped`](GCWM/tests/test_lite_milestone_review.py)、[`test_same_endpoint_revision_and_unknown_do_not_override_counterevidence_but_new_fit_can`](GCWM/tests/test_lite_milestone_review.py)。

- **2026-12-17 · Lite v125 策略记忆**　过去从注释和打印输出推测策略，可能带回过期预检。改为在阶段重建时选取最后一份已采纳的策略，标明来源和未验证属性。若来源仍在最近 9 轮中则不重复注入。图谱按当前操作提供有效的测量中心和来源步，执行记录单列曾被阻塞的动作。策略与测量分别限长，策略不改变图谱事实、里程碑结果或执行授权。见 [`test_lite_strategy_keeps_graph_estimates_separate_and_expires_failed_fits`](GCWM/tests/test_lite_summary.py)、[`test_lite_strategy_keeps_blocked_motion_while_discarding_old_search_noise`](GCWM/tests/test_lite_summary.py)、[`test_lite_strategy_surfaces_earlier_block_without_replaying_old_preview`](GCWM/tests/test_lite_summary.py)。

- **2026-12-17 · Lite v125 精简校验**　间距证据不足与区间触边改为自验旁的 `spacing_warning`，随动作回执和图谱保留。可靠越界仍拒绝。见 [`test_lite_measurement_reuses_only_the_host_result`](GCWM/tests/test_lite_placement.py)。

- **2026-12-17 · v125 分阶段归档**　Lite 将早期调用和回复整体归档，替代只缩短标准输出的处理。重建时保留最近 9 轮完整调用和回包，同步整理图片、只读图谱和失败记录。摘要仅在重建时更新，不改变动作权限。已交付原图仍可回查。新增 `cache_hit_rate` 和 `uncached_input_tokens`。见 [`test_lite_stage_keeps_paired_views_action_reference_and_checkpoint`](GCWM/tests/test_openai_runtime.py)、[`test_summary_uses_current_graph_without_marking_facts_read`](GCWM/tests/test_lite_summary.py)、[`test_lite_can_reopen_a_delivered_view_after_stage_archival`](GCWM/tests/test_views.py)。

- **2026-12-17 · v125 精简与修复**　Lite 优先在图像淘汰时批处理早期输出，无新图时按上一轮用量及积累轮数处理。后续并入分阶段归档，采用 9 轮保留窗口。原文留档，不增加总结请求。见 [`test_lite_history_preserves_safety_feedback_and_decisions`](GCWM/tests/test_openai_runtime.py)、[`test_lite_history_keeps_checkpoint_and_latest_views_while_planning`](GCWM/tests/test_openai_runtime.py)。

- **2026-12-16 · v125**　Lite 的 `policy_self_check` 仅在明确的数值间距判定中核对调用记录。主模型能收到缺失证据和下一步操作，普通自验不引入审核请求。见 [`test_lite_unmeasured_spacing_keeps_actor_claim_and_reports_uncertainty`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · v123 Bug 修复**　Lite 主动放弃并尝试归位后如实返回受阻，停止主模型循环。普通归位失败、参数错误和外部结束仍走原分支。见 [`test_lite_blocked_home_ends_only_a_valid_give_up`](GCWM/tests/test_lite_review.py)。

- **2026-12-16 · Lite**　按实例启用 `lite_mode`，覆盖继承的专家配置。主模型自行裁决里程碑和放弃，停用执行纠错及实验派发审计。原版固定前缀与工具定义保持原样。见 [`test_lite_first_request_example_and_audit_isolation`](GCWM/tests/test_lite_prompt.py)、[`test_lite_only_changes_guide_and_keeps_live_signatures`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-16 · v122 迭代 2**　审计由底层几何返回移到 RGB 复核之后。隐式目标必须匹配图谱，显式双臂分配继续按各自目标检查。派发前拒绝记零步，获批放弃的自动归位仍须经过运动检查，收尾暂停返回给模型。见 [`test_unassigned_stale_goal_never_closes_or_advances_the_graph`](GCWM/tests/test_iteration.py)、[`test_only_approved_cleanup_can_home_without_unfinished_goal_selection`](GCWM/tests/test_iteration.py)、[`test_paused_final_hold_stays_a_tool_error`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v122 迭代 1**　可选记录本轮模型调用编号、代码摘要、技能预检、异常和图谱增量。工作手真实指令逐次关联派发和反馈，拒绝不完整的引用、非法关节数据或失配的回包。开关随策略实例设置，观测与验收结论不会由日志自动构造。见 [`test_iteration_journal_keeps_graph_snapshots_outside_prompt`](GCWM/tests/test_scene_play.py)、[`test_graph_gate_matches_frozen_decision_and_explicit_goals`](GCWM/tests/test_iteration.py)、[`test_invalid_action_never_enters_queue`](GCWM/tests/test_dispatch_audit.py)、[`test_broken_reply_stops_before_another_queued_action`](GCWM/tests/test_dispatch_audit.py)。

- **2026-12-16 · v122**　纠错请求原先只带主模型正文。缺少正文时从当前 Python 调用提取首条独立注释，最多 200 字符，以 `unverified_actor_comment` 单独传入。没有注释时不补写。受阻时比较替代方案与局部纠偏，已有释放限制一并传入。沿用原纠错入口。见 [`test_actor_note_is_optional_and_separate_from_evidence`](GCWM/tests/test_strategy_memory.py)。

- **2026-12-15 · v118 Bug 修复**　以前掉件时，清除场景载荷后仍反复要求箱沿标点。实测闭爪持物后夹距降到止点且附有同一动作的抓持复核图时，在当次执行复核的系统消息中说明可选的 `failure.empty_after_loss`。仅在图中能看清指定手已空且掉落物与手分离时允许确认。缺图、缺确认或错手都不解锁。[`test_loss_review_only_extends_the_system_message_with_image_and_candidate`](GCWM/tests/test_empty_recovery.py)、[`test_open_after_loss_requires_matching_visual_verdict_and_clear`](GCWM/tests/test_empty_recovery.py)。

- **2026-12-14 · v118** 输出回包过去会反复携带 Python 容器分隔符后的空格。现在只精简新发给主模型的 `stdout`、`value`，保留字符串、数字、顺序及原始事件。已发送的消息不重写，异常和标点残缺的输出保留原样。[`test_compact_display_only_changes_new_model_feedback`](GCWM/tests/test_openai_runtime.py)。

- **2026-12-14 · v117 Bug 修复** 间距验收与执行纠偏现在先按相同端点、投影轴和可见标点检查矛盾，再压缩证据。补充视角推翻旧结果时，不能用旧编号批准，也不继续建议其横移向量。其他轴和不同物体的测量仍可用。[`test_unknown_does_not_discard_an_unrelated_measurement`](GCWM/tests/test_measurement_reuse.py)。

- **2026-12-14 · v117** 过去测量失败后仍可凭口头估计批准。现在主模型间距用 `a<measurement_id>`，审核工具按本次间距调用顺序编号 `r1`、`r2`。多项距离用 `limit_index` 指定下标。批准时按 `distance_limits` 顺序提交 `distance_refs`。主机按真实回包生成 `distance_checks`，在记录裁决前拦截无依据的批准，拒绝时不登记 `maintain`。单改编号不算新证据。[`test_distance_review_controls_milestone_completion`](GCWM/tests/test_distance_runtime.py)。

- **2026-12-14 · v116** 原先仅动作出错才复核。同一里程碑和预检目标连续三个 Python 回合只有受阻预检、无动作且无优先异常时，启用的执行复核器仅在第三轮给出替代方案。通过、动作、间隔或换目标都会中断计数。禁止当作已执行失败写入。[`test_stalled_previews_request_one_review_before_any_motion`](GCWM/tests/test_preview_stall.py)。

- **v103** 异常复核、里程碑验收和提前放弃各发独立审核请求，统一读取 `execution_reviewer_model`，配置为空时跟随主模型。
- **v104** 每次请求和重试分别记录客户端、服务端及响应编号，诊断编号不进入模型上下文。
- **v107** 仅当同轮回包已完整送达相同 ID 和裁决时精简图注，截断或裁决变化时保留完整解释。
- **v109–v113** v109 将固定说明与本局图文分开，v113 恢复单条 `user` 开场，顺序为固定说明、任务卡、实景图、可选示范。审核请求独立。
- **回归约束** 保留历史开场图，截断回包不能导致验收理由丢失。[`test_initial_images_remain_in_later_provider_requests`](GCWM/tests/test_openai_runtime.py)、[`test_truncated_tool_result_keeps_full_review_in_caption`](GCWM/tests/test_openai_runtime.py)。

## 抓取与释放

<a id="robo-move_to"></a>

### `robo.move_to`

`robo.move_to(xyz: Sequence[float], arm: str = 'right', gripper: int = 0, pitch: float | None = None, yaw: float | None = None, roll: float | None = None, path: str = 'auto', *, speed: float = 1.0, opening: float | None = None, entry_gap_mm: float | None = None, gap_mm: float | None = None, contact: dict | None = None, position_tol_mm: float = 10.0, angle_tol_deg: float = 5.0, grasp: dict | None = None, pick: dict | None = None) -> Move`

- **2026-12-22 · Lite v127**　`move_to` 和 `move_both` 单侧入位可附带 `pick`，记录目标、部位、接近方向和闭合线。只用于跟踪尝试，不改变几何、接触证据或闭爪权限。见 [`test_failed_or_unknown_entry_cannot_label_a_later_close`](GCWM/tests/test_pick_memory.py)。

- **2026-12-22 · Lite v127**　单臂持物直线进给或明确载荷接触后，有相邻图像支持时给出末端滞后提示。对侧静止载荷可维持起点已有的支撑接触。见 [`test_contact_move_carries_tip_lag_without_changing_permissions`](GCWM/tests/test_fit_feedback.py)。

- **2026-12-22 · Lite v126**　抓取几何、持物转腕和到位精度不再单独否决可解动作。实际未到位仍报告 `reached=False`。沿途逆解不可用、关节越限和碰撞仍会停止。见 [`test_lite_pad_fit_is_advice_on_route_and_dispatch`](GCWM/tests/test_lite_motion.py)、[`test_lite_dual_turn_still_rejects_unsafe_paths`](GCWM/tests/test_lite_loaded_turn.py)。

- **2026-12-21 · v126**　空爪从位于指间的物体沿腕轴后撤，按[双臂撤手判定](#robo-move_both)保留静态障碍。真实推拉和带载移动仍按原流程处理。

- **2026-12-21 · v126**　替代旧的强制复测。贴边推拉完成后无可用跟踪时可继续，仍核对沿途扫掠、实测异常和未完成动作。见 [`test_incomplete_slide_still_prevents_silent_retry`](GCWM/tests/test_slide_motion.py)。
- **2026-12-20 · Lite v126 · 回包消歧**　与双臂共用动作反馈。试提异常时提示先检查物体两端，依赖检查结果的动作可在 Python 里按 `ready` 分支。见 [`test_reached_is_independent_of_object_outcome`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-20 · Lite v126**　保留所有数值速度。可选 `speed='auto'` 按接触、负载、姿态与近桌净空确定插值密度，原碰撞与到位判断不变。见 [`test_numeric_slow_motion_is_not_replaced`](GCWM/tests/test_motion_pace.py)。

- **2026-12-18 · Lite v125 Bug 修复**　实测撤离已清空原接触区域后，空爪可保持部分开度继续沿原轴直退。即使前一段仅略超指定位姿精度，仍保留原到位失败和暂停，下一轮按实测撤离状态预检。不能凭撤离许可再闭爪。见 [`test_lite_continue_after_verified_position_miss`](GCWM/tests/test_lite_exit_continuation.py)。

- **2026-12-18 · Lite v125 Bug 修复**　持物手原位增大开度时可重述当前位姿，和仅指定夹距复用同一释放检查，保留原运动学与碰撞检查。见 [`test_lite_stationary_open_matches_gripper_only`](GCWM/tests/test_lite_stationary_open.py)。

- **2026-12-17 · Lite v125 Bug 修复**　抓取接触点在稳定区内、仅误差带轻微触边时可入位，具体偏差写入 `Move.note`。夹距不足仍在运动前拒绝。见 [`test_lite_marginal_grasp_reaches_and_closes_with_advice`](GCWM/tests/test_lite_motion.py)。
- **2026-12-17 · Lite v125 精简校验**　取消双持时仅按目标转角拒绝单臂调姿。两侧载荷仍进入规划和避碰。见 [`test_dual_load_single_arm_dispatch_keeps_the_loaded_ik_branch`](GCWM/tests/test_lite_loaded_turn.py)。

- **2026-12-17 · v125 精简与修复**　与双臂共用试松后的撤离判断。已确认的直退可按原姿态执行，未取得依据的原位试松须先恢复支撑证据。见 [`test_checked_partial_release_can_open_after_measured_withdrawal`](GCWM/tests/test_withdrawal.py)。

- **2026-12-17 · v125 修复**　入位总夹距可写 `entry_gap_mm`。保留原有开度范围和碰撞检查。`tcp_reached` 与 `reached` 同义，仅描述腕姿和位置。见 [`test_gap_aliases_reject_invalid_mm_before_preview_or_motion`](GCWM/tests/test_v125_gap_aliases.py)、[`test_conflicting_jaw_requests_never_dispatch`](GCWM/tests/test_v125_gap_aliases.py)。

- **2026-12-16 · v125**　闭合双指深入保护盒时，向外水平运动可能勾住内壁，按短试移和跟随检查处理。明确的外沿撤手继续放行。见 [`test_closed_outer_edge_withdrawal_needs_no_trial`](GCWM/tests/test_slide_contact.py)。

- **2026-12-16 · v123 Bug 修复**　原地处在指尖余量内时，允许保持夹爪目标向上直撤。新开合、横移以及下探仍受限。见 [`test_table_margin_single_arm_requires_keep_even_without_scene`](GCWM/tests/test_robodojo_motion.py)。

- **2026-12-16 · Lite**　到达实测抓点后保存当前几何，用于下一次原地闭爪。仅预检通过或尚未到位不能授权。见 [`test_lite_close_requires_consistent_geometry`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v122 迭代 17**　`move_to`、`move_both` 与 `insert` 共用同一目标的跟踪进度。微小单轴过冲不计进度，实测扫掠仍检查新障碍。边界与对照见 `move_both` 和 [`test_contact_rechecked_on_settling`](GCWM/tests/test_contact_settling.py)。
- **2026-12-16 · v122 迭代 15**　同一末路点跟踪补偿保留首次下发前的关节读数。实测已跨过原接触起点时，从该起点重新检查剩余扫掠。原预检、首次下发及其他物体的保护不变。见 [`test_contact_rechecked_on_settling`](GCWM/tests/test_contact_settling.py)。
- **2026-12-16 · v122 迭代 11**　分段接近的前置点实际到位后，用同一步腕图检查预期夹持中心是否落在可疑边缘。命中时在动作摘要和图谱提示复测，缺图或歧义时不提示，不新增闭爪许可或运动拦截。见 [`test_staged_view_hint_expires_without_granting_closure`](GCWM/tests/test_entry_view.py)、[`test_wrist_edge_across_entry_centre_is_advisory`](GCWM/tests/test_entry_view.py)。

- **2026-12-16 · v122**　沿撤离方向实测退距已足、仅更严位置目标未达时保留原未到位和暂停，同时记录已退离。碰撞、夹距或角度异常、端点不可信时保留保护。见 [`test_measured_clearance_survives_position_miss`](GCWM/tests/test_verified_retreat.py)、[`test_only_verified_position_miss_can_end_release`](GCWM/tests/test_verified_retreat.py)。

**2026-12-15 · v120**　保持夹持时沿途检查夹距和腕图，异常可在到达前暂停。

- **2026-12-15 · v118 Bug 修复**　持物自动规划在原路径无法直达时，复用已有逆解比较累计转角、抓取点路程和步数。单次绕转超过 185° 且比目标多转超过 90° 时拦截该持物分支。空手保持原选择，必要调姿仍可执行，减速不改变分支。[`test_slowing_a_turn_cannot_switch_the_wrist_branch`](GCWM/tests/test_loaded_motion.py)、[`test_unloaded_motion_preserves_the_original_branch`](GCWM/tests/test_loaded_motion.py)、[`test_right_wrist_uses_scene_load_and_allows_a_large_required_turn`](GCWM/tests/test_loaded_motion.py)。

- **2026-12-14 · v118 Bug 修复** 部分松爪后的撤离若误用 auto，以前会被提示补抓取几何。对方向正确但被入位检查拒绝的撤离，现明确建议保持夹距与腕姿直退。新抓取和主动转腕仍不继承退出依据。[`test_short_exit_can_be_executed_after_partial_open`](GCWM/tests/test_exit_search.py)、[`test_exit_search_ignores_unrelated_or_unverified_routes`](GCWM/tests/test_exit_search.py)。

- **2026-12-14 · v118 Bug 修复** 以前显式传腕角会中断撤离。现在用本段起始腕姿补齐省略项，目标和实测旋转都相对最初姿态检查。等价写法可通过，分段转动累计超过 1° 不再计为原姿态撤离。[`test_push_exit_keeps_original_reference_and_accepts_current_pitch`](GCWM/tests/test_withdrawal.py)、[`test_oblique_exit_does_not_accumulate_small_turns`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v118** 复核通过、部分松爪后，直线撤离使用最新的已验证插入结果判断。旧滑移记录仍阻止过期偏移，但不再否定之后的新实测。新增矛盾时保持原保护。[`test_remeasured_grasp_can_exit_but_new_slip_stops_it`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v116** 已核验的局部释放允许以 KEEP、直线、原腕姿退出，执行后以实测位移判断是否离开已卸载物体。请求终点不能代替实际反馈。[`test_measured_exit_short_of_payload_keeps_support`](GCWM/tests/test_withdrawal.py)。

- **v108** 省略全部姿态角时沿用实测旋转矩阵，显式 `roll` 不再自动替换为翻转 180° 的解。必要调姿在接触前完成，等价路线优先保留头部视野。
- **v109** 下发前按规划终点复算位置和角度误差，默认 10 mm、5°，允许按目标收紧。执行后按实测姿态验收，求解失败可读 `ik_error`。
- **v114** 初版在双手均有负载记录时，预检和执行按相对旋转矩阵拦截单段转角 ≥45°。单手持物仍允许倾倒、对齐。
- **v114 修复 · 2026-12-13** 定宽入位含此前已执行的部分开度加 `KEEP`。缺少接触几何时下发前停止。空中预接近可与带 `grasp` 的最终 `KEEP` 入位共同预检。纠偏须与原夹持面相符。
- **v114 授权修复 · 2026-12-13** 带 `grasp` 的入位被拒且下发 0 步时，用当前腕姿、反馈开度和原指令重新验算。只有当前抓取也不成立才撤销旧几何及闭爪授权。按精确求解窗口识别同一姿态，另核对已到达的原请求和实测端点，避免追踪误差掩盖重复请求。[`test_rejected_grasp_at_current_pose_requires_fresh_geometry`](GCWM/tests/test_robodojo_colour.py)、[`test_tracking_error_distinguishes_repeated_target_from_nearby_candidate`](GCWM/tests/test_robodojo_colour.py)、[`test_rejected_depth_at_nearby_pose_still_fits_live_pads`](GCWM/tests/test_robodojo_colour.py)。
- **v114 追加修复 · 2026-12-13** 改为在执行入口核对显式测量，取代上条依赖 0 步回包的处理。同位深度超限与收窄提议同时发生时，不再保留旧授权。重复目标回退判断按单精度表示误差分别比较坐标、角度，仍须停在原端点。精确求解、到位与指垫容差均不变。[`test_grasp_measurement_precedes_narrowing_refusal`](GCWM/tests/test_robodojo_colour.py)、[`test_tracking_error_distinguishes_repeated_target_from_nearby_candidate`](GCWM/tests/test_robodojo_colour.py)。
- **v114 回包检查 · 2026-12-13** 首次带测量的请求尚无缓存腕姿时先读取状态。读取失败不得下发动作。如果动作已经发生但回包丢失，仍须阻止未复核的闭爪。分别验证两种故障，避免只测到前者。[`test_first_grasp_needs_live_state_before_dispatch`](GCWM/tests/test_robodojo_colour.py)、[`test_precision_pick_partial_open_after_delivery_failure_still_arms`](GCWM/tests/test_robodojo_colour.py)。
- **v114 复核 · 2026-12-13** 取代按三个角度逐个比对的做法。按下发前的腕姿解析省略的角度，保存目标旋转矩阵。即使存在正常跟踪偏差，等价的角度写法也须核对新的接触几何。仍检查原坐标和实际端点，不改变任何运动学容差。[`test_tracking_error_distinguishes_repeated_target_from_nearby_candidate`](GCWM/tests/test_robodojo_colour.py)。
- **v115 · 2026-12-13** 受保护路径以前把闭爪经验估宽也用于实测关节。现在有明确关节反馈时，按读数与目标覆盖的整个行程计算指段外边界。无法确认反馈约定时保留保守范围。指垫可按实测平面复核，单点深度规则保留。[`test_measured_joints_resolve_clearance_but_unmarked_or_unknown_sources_do_not`](GCWM/tests/test_hand_envelope.py)、[`test_first_collision_identifies_local_hand_section_and_world_pose`](GCWM/tests/test_hand_envelope.py)。
- **回归约束** 预接近至闭爪不擅自翻腕，预检通过后仍须满足实测容差。[`test_bottle_pick_preserves_roll_from_pregrasp_to_closure`](GCWM/tests/test_robodojo_motion.py)、[`test_measured_arrival_respects_strict_angle_after_passing_preflight`](GCWM/tests/test_robodojo_motion.py)。 [`test_missing_entry_geometry_stops_both_arms_before_motion`](GCWM/tests/test_robodojo_colour.py)、[`test_small_grasp_and_checked_free_waypoint_work_without_relaxing_final_entry`](GCWM/tests/test_robodojo_colour.py)。

- **v119 · Slide** 单臂移动也要检查物体路径和上一次试移结果，不能通过切换接口跳过复测。[`test_slide_continuation_keeps_predictions_local`](GCWM/tests/test_slide_motion.py)。

- **v119 追加修复**　全开时重复 `OPEN` 与保持开度采用相同检查。按受力指相对接触面的沿程变化判断撤手，内侧指横穿薄条须拦截，沿原路分段退开仍可执行。[`test_repeat_open_and_small_height_change_cannot_hide_a_slide`](GCWM/tests/test_slide_contact.py)、[`test_inside_finger_cannot_cross_a_narrow_part_as_a_retreat`](GCWM/tests/test_slide_contact.py)、[`test_short_retreat_preserves_unverified_slide_until_clear`](GCWM/tests/test_slide_contact.py)。

<a id="robo-move_both"></a>

### `robo.run_moves`

`robo.run_moves(segments: list, *, milestones=None, stop_if=None) -> dict`

- **2026-12-23 · v127**　将原先需自己编写的连续动作循环封装成可选调用。按给定顺序执行 `move_both` 参数，支持夹爪、双臂和模型给出的段间判断。保留每段原始反馈，累计步数，同一对手臂只计一次。见 [`test_run_moves_keeps_explicit_grip_and_lift_in_one_cell`](GCWM/tests/test_run_moves.py)。
- **回归约束**　不猜测下一段，不改变单步接口和既有掉件中断。允许调用方自行决定是否依据接触证据结束。见 [`test_run_moves_preserves_actual_interruptions`](GCWM/tests/test_run_moves.py)、[`test_run_moves_stops_only_at_callers_condition`](GCWM/tests/test_run_moves.py)。

### `robo.move_both`

`robo.move_both(left: dict, right: dict, *, contact: dict | None = None, milestones: dict[str, int] | None = None) -> DualMove`

- **2026-12-22 · Lite v127**　普通运动中的载荷跟随异常通过 `load_motion` 单列，不改写机械臂到位状态，也不暂停执行。只动一臂时，静止侧仅复用同一部位已有的支撑接触。见 [`test_regular_move_delivers_lag_to_actor_with_reached_unchanged`](GCWM/tests/test_fit_feedback.py)。

- **2026-12-22 · Lite v126**　两臂分别报告抓取提示。里程碑审计只记冲突，重复遇到同一障碍不阻止新的可行请求。保留每轮预检计算预算。见 [`test_lite_audit_records_stale_goal_without_vetoing_close`](GCWM/tests/test_iteration.py)、[`test_lite_repeated_obstacle_does_not_preempt_a_different_move`](GCWM/tests/test_preview_search.py)。

- **2026-12-21 · Lite v126**　若首次撤离没有直接运动估计，腕图载荷颜色明确且头图只有一个可信新匹配，`release_change` 提供预计位置、观察位置和像素残差。残差不能证明倾倒。单元内继续运动时保留原始帧号。见 [`test_exit_reports_only_appearance_residual`](GCWM/tests/test_release_change.py)、[`test_release_cue_survives_quiet_call_without_changing_hold_policy`](GCWM/tests/test_lite_object_feedback.py)。

- **2026-12-21 · v126**　原先即使两侧指垫都已离开物体，最近指节的微小横移也可能把后撤判成推拉。仅在物体处于指间、没有前次推拉记录、沿腕轴后退且取消接触豁免后整条路径仍安全时，允许按静态场景撤手。夹爪子结果继承整段的 `blocked` 状态。见 [`test_open_jaws_back_off_between_stationary_guards`](GCWM/tests/test_slide_contact.py)、[`test_open_jaw_exit_cannot_push_sideways_or_cross_an_obstacle`](GCWM/tests/test_slide_contact.py)。

- **2026-12-21 · v126**　替代内壁试移硬限制。20 mm 仅作首推建议。`followed` 和 `confirmed` 均表示跟随，实测停滞或偏转仍需处理。见 [`test_inner_pull_trial_is_optional_and_stall_is_protected`](GCWM/tests/test_slide_contact.py)。
- **2026-12-20 · Lite v126 · 决策反馈**　原有到位结果与物体跟随证据分开。试提单独记录未检查、证据不足、运动一致或疑似滞后。夹距改变仍按既有规则报告。见 [`test_follow_is_distinct_from_grip_and_motion`](GCWM/tests/test_lite_grip_feedback.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　到位字段仍仅描述机械臂。夹距变化、物体远端滞后或推拉未确认时，优先展示物体状态和复核建议。原停顿与动作权限保持不变。见 [`test_reached_is_independent_of_object_outcome`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-20 · Lite v126**　首次试提的远端跟随异常附带近远端位移、可见特征点与恢复选项。远端轨迹不足时不推断拖行，不改变已有夹距保护。见 [`test_trial_lag_is_visible_after_another_action_and_never_pauses`](GCWM/tests/test_lift_flow.py)、[`test_weak_or_irrelevant_evidence_is_silent`](GCWM/tests/test_lift_flow.py)。

- **2026-12-20 · Lite v126**　每臂可选 `speed='auto'`，同步操作、抓持存疑或改变开度时保持谨慎速度。单臂通过预检后沿用同一调速计算。见 [`test_free_pace_is_opt_in_and_same_in_preview_and_execution`](GCWM/tests/test_motion_pace.py)。

- **2026-12-18 · Lite v125 Bug 修复**　两手各自跟踪已脱离后的连续退避。保持开度的直退可继续，反向、转腕、横向偏移及新载荷不沿用空爪参照。仍检查真实扫掠碰撞。见 [`test_lite_released_hand_can_reenter_without_bypassing_collision`](GCWM/tests/test_lite_exit_continuation.py)。

- **2026-12-18 · Lite v125 Bug 修复**　按每只手的实测位姿和开度识别原位张爪，保留部分张爪的撤离参照。移动、换手和已检测的掉件继续受原有检查约束。见 [`test_lite_explicit_partial_open_preserves_withdrawal`](GCWM/tests/test_lite_stationary_open.py)、[`test_lite_stationary_open_excludes_motion_and_handoff`](GCWM/tests/test_lite_stationary_open.py)、[`test_lite_stationary_open_preserves_detected_loss`](GCWM/tests/test_lite_stationary_open.py)。

- **2026-12-17 · Lite v125 Bug 修复**　逐手检查接触点，轻微触边只提示对应手。另一侧的明确冲突仍阻止整段。已释放的空手撤离时，保持开度和显式全开均接受碰撞检查。见 [`test_lite_marginal_grasp_reaches_and_closes_with_advice`](GCWM/tests/test_lite_motion.py)。
- **2026-12-17 · Lite v125 精简校验**　缺少或部分写错里程碑映射不再阻止运动，也不会自动完成任务。双持调姿按实际路径检查，保留异常绕转保护。见 [`test_lite_partial_milestones_match_graph_and_motion`](GCWM/tests/test_auto_action_checks.py)、[`test_lite_dual_turn_still_rejects_unsafe_paths`](GCWM/tests/test_lite_loaded_turn.py)。

- **2026-12-17 · v125 精简与修复**　部分试松不足或复核无效时，移除载荷盒不能令工作手直接退离入座区。保留区内微调、带载搬运、已确认的分段撤离。与单臂和预检使用相同判据。见 [`test_unverified_partial_opening_keeps_the_seat_available_for_recovery`](GCWM/tests/test_withdrawal.py)。

- **2026-12-17 · v125 修复**　两侧均可用 `entry_gap_mm`。`tcp_reached` 仅汇总有 Move 回包的手，无位姿回包返回 None。夹爪、物体结果与整段执行状态仍分开读。见 [`test_arm_arrival_is_separate_from_gripper_and_object_outcomes`](GCWM/tests/test_v125_decision_contract.py)。

- **2026-12-16 · v125**（v126 已调整）　内壁外拉试移后需要跟随证据。可沿原路径短退，不能越过入口或穿过对面。Lite 同步跟踪另一手的持物异常与本手的释放变化。见 [`test_inner_pull_trial_is_optional_and_stall_is_protected`](GCWM/tests/test_slide_contact.py)。

- **2026-12-16 · Lite v124 提示**　同轮串联时每段都用本次实际结果 `r.reached and not (r.blocked or r.truncated)`。允许正常到位后继续。部分到位、受阻或截断均停止，报告实际进展。接触前或出现滑移、需要新图时结束连续动作。见 [`test_lite_conditional_moves_use_actual_feedback`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-16 · v123 Bug 修复**　只允许从实测起点、保持原夹爪指令的手恢复。首个插值区间的整个手部保护包络须持续升高，后续采样恢复原限制。见 [`test_table_margin_allows_only_checked_lift_from_feedback`](GCWM/tests/test_robodojo_motion.py)。

- **2026-12-16 · Lite**　原地开合沿用单手条件，换手或移动仍检查实际交接和支撑。见 [`test_measured_approach_and_flat_release`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v122 迭代 17**　已进入许可区后，个别轴轻微越过终点曾使重试退回整段起点。现要求各轴独立跨过接触起点，剩余偏差不超过各自许可尾段，越界总量最多 0.1 mrad，整段投影仍未过终点。仅计算进度时将过冲轴计到终点，原始读数仍用于位姿和剩余扫掠。见 [`test_settle_servo_overrun_never_credits_a_lagging_joint`](GCWM/tests/test_contact_settling.py)。
- **2026-12-16 · v122 迭代 15**　同一关节目标重试时只核对获准接触的一侧，检查关节进度、腕姿与 TCP 剩余行程。切换路点清空起始参照。保持臂、交接、超调、停滞及新障碍不能借用进度。见 [`test_settle_progress_is_local_to_the_contact_arm`](GCWM/tests/test_contact_settling.py)、[`test_contact_rechecked_on_settling`](GCWM/tests/test_contact_settling.py)。
- **2026-12-16 · v122 迭代 14**　初次试推被拒后，若重复的开闭命令与上次设定一致，且实测关节已到对应端点，允许用 KEEP 生成退开、重新接近和试移的候选。原请求仍拒绝，三段只做预检。无实测、指令不明、夹持监测中或仍需改变夹距时不做转换。见 [`test_slide_setup_requires_independent_stop_evidence`](GCWM/tests/test_slide_motion.py)。
- **2026-12-16 · v122 迭代 13**　接近到位仍可能离物体太远。首次 Slide 遇到这种零步拒绝时，沿用原有三段预检，通过后在当轮反馈中提供 `slide_setup`。保留暂停和零派发，实际接触和跟随须分别确认。变更场景会撤销建议。见 [`test_explicit_slide_setup_after_short_approach`](GCWM/tests/test_slide_motion.py)。

- **2026-12-16 · v122 迭代 11**　分段接近的前置点实际到位后，用同一步腕图检查预期夹持中心是否落在可疑边缘。命中时在动作摘要和图谱提示复测，缺图或歧义时不提示，不新增闭爪许可或运动拦截。见 [`test_staged_view_hint_expires_without_granting_closure`](GCWM/tests/test_entry_view.py)、[`test_wrist_edge_across_entry_centre_is_advisory`](GCWM/tests/test_entry_view.py)。

- **2026-12-16 · v122 迭代 4**　修正迭代 3 的双臂遗漏。保留实际闭爪返回的 `holding=None`，向图谱与纠错专家提供未确认状态。仅关节反馈可报告实测夹距，静止手缺字段维持原义。见 [`test_no_closure_stop_survives_actual_motion_summary`](GCWM/tests/test_iteration.py)、[`test_ready_is_not_contact_permission_and_unconfirmed_closure_is_reported`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v122 迭代 3**　单独传 `gripper=KEEP` 且不移动时提示 `hold=True`，两臂仍需提交有效动作。纯格式错误不派发。闭爪未确认夹持时图谱提示检查两侧接触。见 [`test_stationary_keep_gives_an_actionable_error_without_dispatch`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v122**　逐手按实际反馈复核直线退离，原动作结果不变。工作手未动时，观察手可独立换位，先前碰撞后缩小的保护范围仍需检查。见 [`test_stationary_squeeze_allows_observer_motion_but_new_path_keeps_checking`](GCWM/tests/test_proxy_guard.py)。

**2026-12-15 · v121**　单、双臂动作共用撤离核对。只有实际执行且满足撤离条件后，才在对应动作的记录中写入 `verified_exits` 和手臂名称。预检、清理尖端或切换目标都不能代替实测。见 [`test_redundant_tip_cleanup_needs_a_measured_exit`](GCWM/tests/test_release_cleanup.py)。

**2026-12-15 · v120**　静止的持物手也监测。夹持异常归给对应抓持周期。出现 `grasp_alerts` 后需重新确认物体和接触点。

- **2026-12-15 · v118 Bug 修复**　双臂执行和单臂执行沿用同一持物路径选择。显式到位容差、双持、碰撞和沿程检查继续生效。[`test_loaded_path_honours_explicit_tolerances_in_preview_and_dispatch`](GCWM/tests/test_loaded_motion.py)、[`test_loaded_turn_cannot_override_strict_miss_or_obstacle`](GCWM/tests/test_loaded_motion.py)。持物首选路径预检受阻时，从同一起点重查已有合格逆解和双臂同步轨迹。显式直线不改走关节摆动。全被挡时保留原碰撞原因，执行途中不切换路线。[`test_loaded_turn_retries_a_clear_branch_in_preview_and_dispatch`](GCWM/tests/test_loaded_motion.py)、[`test_loaded_turn_blocks_before_dispatch_when_post_also_hits_payload`](GCWM/tests/test_loaded_motion.py)、[`test_loaded_turn_never_substitutes_a_swing_for_a_required_line`](GCWM/tests/test_loaded_motion.py)、[`test_loaded_fallback_keeps_the_other_arm_and_projects_the_next_segment`](GCWM/tests/test_loaded_motion.py)。

- **2026-12-14 · v118 Bug 修复** 受保护手张开时，执行与双臂预检共用同一开度、未完成行程和证据判断。两手分别核对，当前授权有效的另一手不受影响。撤离建议需要调用方单独提交，执行仍重新检查。[`test_two_arm_preview_checks_both_releases_without_spending_the_other_mark`](GCWM/tests/test_release_preview.py)、[`test_short_exit_is_a_separate_checked_option`](GCWM/tests/test_exit_search.py)。

- **2026-12-14 · v118 Bug 修复** 原先首段退距不足就丢失参照。连续直退按各手的原始指向和实际端点单独判断，允许另一手移动。即使到位标志为真，实际净退距不足也不能继续张爪。[`test_split_exit_uses_measured_progress_even_when_target_reached`](GCWM/tests/test_withdrawal.py)、[`test_exit_tracks_only_the_moving_hand_and_ends_on_home`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v118** 单个明确的开阔自由空间动作可直接提交，沿用执行前的双臂碰撞与到位检查。精细或狭窄入口仍预检全程。两种移动入口共用撤离判断。[`test_checked_partial_release_can_open_after_measured_withdrawal`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v116** 支持直接展开预检的 `next_move`。仍要为独立目标提供 `milestones`，逐手检查碰撞和接触。不会自动连跑整条路线。[`test_preview_selects_first_complete_route_in_one_cell`](GCWM/tests/test_withdrawal.py)。

- **v0.9、v105** 独立目标可并行，共同搬运按同一物体位姿规划两处接触。短路径先到后保持，双臂不保证刚性同步。
- **v109** 任一侧预计超差，两侧均不下发。独立目标分手检查，共同结果只验收一次。
- **v113–v114** 规划时先检查可并行操作和释放顺序，给取证预留空腕。插入松爪期间固定工作手，允许观察腕移动。双持转角检查与 `move_to` 一致。
- **v114 修复 · 2026-12-13** 单侧缺抓取几何时两臂都不启动。仅给一侧发夹爪指令或重复当前坐标，同样检查收窄。另一臂动作不得恢复已暂停的松爪。
- **v114 授权修复 · 2026-12-13** 同步检查所有被拒的显式抓取测量，逐手撤销矛盾证据。两手都错时各自复测，单侧出错不撤销另一手的有效授权。[`test_rejected_pair_revokes_only_conflicting_grasps`](GCWM/tests/test_robodojo_colour.py)。
- **v114 追加修复 · 2026-12-13** 双臂请求完成参数规范化后，先核对两侧显式测量，再检查释放、收窄、可达性与碰撞。对侧错误不再掩盖本手矛盾。两手均矛盾时均须补测，另一手有效时仍可用。[`test_grasp_measurement_precedes_other_hand_failure`](GCWM/tests/test_robodojo_colour.py)。
- **v114 复核 · 2026-12-13** 双手各用自己的起始腕姿解析目标旋转，与单臂共用同一姿态判断。动作结果未知时同时作废两手的旧状态快照。[`test_tracking_error_distinguishes_repeated_target_from_nearby_candidate`](GCWM/tests/test_robodojo_colour.py)、[`test_grip_uses_current_opening_after_lost_reply_or_history`](GCWM/tests/test_robodojo_colour.py)。
- **v115 · 2026-12-13** 两手分别复核计划和实测开度，新的平面接触证据也在执行及闭爪前复核。任一手不合格仍在首步前拒绝。 [`test_measured_shallow_preview_execution_and_recheck`](GCWM/tests/test_grasp_surface.py)。
- **回归约束** 单侧收紧容差仍能拦截整段，途中一臂受阻要暂停另一臂。[`test_tighter_right_tolerance_blocks_both_arms_and_single_move`](GCWM/tests/test_robodojo_motion.py)、[`test_move_both_pauses_partner_when_one_arm_stalls`](GCWM/tests/test_robodojo_motion.py)。 [`test_late_open_never_squeezes_before_geometry`](GCWM/tests/test_robodojo_colour.py)、[`test_failed_flat_check_freezes_all_followup_frames`](GCWM/tests/test_flat_release.py)。

- **v119 · Slide** 同步检查移动物体与对侧机械臂、夹爪和载荷的沿程间隙。预检后重新检查，调度时按实测关节复核。[`test_slide_sweep_agrees_in_layout_preview_and_dispatch`](GCWM/tests/test_slide_motion.py)。

- **v119 追加修复**　移动物体与工作臂底座、连杆、掌部和未接触的手指也需全程保持净距。原来只在物体起点和假设终点检查工作臂，可能漏掉中段重叠。[`test_slide_cannot_cross_own_base_even_with_clear_endpoints`](GCWM/tests/test_slide_geometry.py)、[`test_only_finger_already_at_the_edge_can_touch_the_part`](GCWM/tests/test_slide_geometry.py)、[`test_working_palm_is_still_checked_when_the_part_moves`](GCWM/tests/test_slide_geometry.py)。

<a id="robo-set_gripper"></a>

### `robo.set_gripper`

`robo.set_gripper(arm: str, gripper: int, opening: float | None = None, *, gap_mm: float | None = None, contact: dict | None = None) -> Gripper`

- **2026-12-22 · Lite v126**　替代旧版授权与撤离进度要求。无需先做抓取或支撑复核，允许分段开合，实际指爪扫掠仍检查。见 [`test_lite_close_after_cancel_keeps_physical_limits`](GCWM/tests/test_lite_motion.py)、[`test_lite_final_open_still_checks_finger_sweep`](GCWM/tests/test_lite_release_flow.py)。

- **2026-12-21 · Lite v126**　开爪时轮廓变化保留在动作记录和图谱中，单凭视觉变化不再暂停同一单元的后续动作。保留独立的碰撞、掉件等中断。见 [`test_release_visual_change_advises_without_interrupting`](GCWM/tests/test_lite_placement.py)、[`test_visual_change_is_recorded_without_pausing_the_next_action`](GCWM/tests/test_release_change.py)。

- **2026-12-21 · v126**　此前访问 `Gripper.blocked` 会在动作已完成后打断 Python。现在读取底层阻塞反馈，未报告时为 `False`。与 `holding`、`truncated` 分开，普通成功打印不增字段。见 [`test_gripper_blocked_branch_continues_after_motion`](GCWM/tests/test_lite_decision_feedback.py)、[`test_gripper_reports_real_interruption`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　`Gripper` 在打印时以 `total_sim_steps` 表示累计仿真步数，`.step` 仍兼容旧代码。查询动作端点使用 `motion.frame_step`，`show` 的 `sim_step` 保留动作内帧号含义。见 [`test_step_projection_preserves_native_access_and_ledger`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-19 · Lite v126 Bug 修复**　无实测夹距时按同一次抓持、保持期间开度突降、清载和当前分离证据核实掉件，空手张爪仍检查完整行程碰撞。见 [`test_corroborated_controller_drop_clears_only_this_pickup`](GCWM/tests/test_lite_cleared_loss.py)、[`test_cleared_drop_preserves_opening_collision_checks`](GCWM/tests/test_lite_cleared_loss.py)。

- **2026-12-19 · Lite v126 Bug 修复**　确认掉件并清理旧载荷后，空手在原位张开沿用碰撞检查，旧支撑条件不再阻塞。未确认分离、存在有效载荷或障碍时仍按原流程处理，旧闭爪许可不复用。见 [`test_lite_loss_survives_settling_until_fresh_separation`](GCWM/tests/test_lite_retention.py)、[`test_lite_delayed_loss_does_not_skip_intervening_evidence`](GCWM/tests/test_lite_retention.py)。

- **2026-12-18 · Lite v125 Bug 修复**　已撤离的空手在原地继续部分张开后，可按实测新夹距继续直退。收窄或新抓持不能复用该状态。见 [`test_lite_exit_chain_survives_stationary_widening`](GCWM/tests/test_lite_exit_continuation.py)。

- **2026-12-17 · Lite v125 Bug 修复**　已完成释放的空爪重复清理后可继续全开。部分松爪、交接或新一轮抓持仍按当前状态检查。闭爪时复算轻微触边并在工具回包提示。见 [`test_lite_completed_release_cleanup_is_idempotent`](GCWM/tests/test_lite_release_flow.py)。
- **2026-12-17 · Lite v125 精简校验**　原地松爪复用当前物理状态，试松后可先全开或先撤离。旧标点不足不要求回到入口。发现夹距异常、碰撞或交接风险仍需处理。见 [`test_lite_insert_trial_release_and_clear_in_either_order`](GCWM/tests/test_lite_release_flow.py)、[`test_lite_uncommanded_narrowing_during_retreat_is_advisory`](GCWM/tests/test_lite_release_flow.py)。

- **2026-12-17 · v125 精简与修复**　补充 v121 的零步拒绝处理。原位全开遇到障碍，只有双臂未变、两个步数均为零且无告警时，已通过的部分开启才保留几何起点。拒绝撤销接触证据，须重新复核支撑、实际退至安全距离才可全开。原位碰撞仍拦截。见 [`test_lite_blocked_full_open_preserves_measured_trial_and_checks_wall`](GCWM/tests/test_release_cleanup.py)、[`test_refusal_must_prove_stationary_undisputed_state`](GCWM/tests/test_release_cleanup.py)。

- **2026-12-16 · v125**　Lite 使用当前抓持的已登记载荷范围和开爪前后已有图像，检查相同腕姿下的可见轮廓和头图平面运动。当时显著变化会暂停本轮剩余运动，v126 已改为提示。抓持交接另走原路径。见 [`test_visible_release_motion_is_independent_of_the_command`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · v123 Bug 修复**　没有登记障碍时也检查起点的桌面余量。指尖已在限制内时，原地开合不属于直撤。见 [`test_table_margin_single_arm_requires_keep_even_without_scene`](GCWM/tests/test_robodojo_motion.py)。

- **2026-12-16 · Lite**　原地闭爪可复用当前有效抓点。普通原地放置由主模型确认支撑，失败的支撑复核继续阻止张开。见 [`test_lite_failed_support_recheck_does_not_freeze_opening`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v122 迭代 8**　显式重闭建立新抓持周期，`move_both` 的原位闭爪遵循同一规则。搬运时保持闭爪、零步拒绝不重建周期。只有在原夹持有停止反馈、未发现滑移或释放后移位、重闭再次有停止反馈时，才可沿用原主体作为假设。碰撞许可和闭爪授权不变。见 [`test_stationary_reclose_without_obstacle_and_carry_have_one_subject`](GCWM/tests/test_scene_graph.py)、[`test_first_close_on_payload_obstacle_has_no_known_subject`](GCWM/tests/test_scene_graph.py)。

- **2026-12-16 · v122**　撤离判定与精确到位分开。撤离成功仍需下一次动作单独申请张开。短退或受阻不能解除原保护。见 [`test_uncleared_or_blocked_exit_keeps_release_guard`](GCWM/tests/test_verified_retreat.py)。

**2026-12-15 · v121**　此前张爪受阻会同时丢失尖端几何。现在仅当后端明确拒绝、环境步数与动作回包均为零、双臂状态不变且无截断或滑移告警时，保留尖端与配对参照。旧接触证据和撤离许可仍失效，重试前须重新验证支撑。回包丢失、步数不明或发生运动时不得沿用该几何。见 [`test_refused_open_preserves_geometry_but_requires_fresh_support`](GCWM/tests/test_release_cleanup.py)、[`test_refusal_must_prove_stationary_undisputed_state`](GCWM/tests/test_release_cleanup.py)。

**2026-12-15 · v120**　监测对侧手。受阻中断的闭合不能推定成功。主动张爪不触发本手滑移警报。

- **2026-12-15 · v118 Bug 修复**　持物后夹距降至实测止点、同一动作复核图确认物体已脱落且清除该手载荷，才可结束旧松爪保护。精配、支撑、错误手及过期复核不适用。重新闭爪仍须验证。[`test_loss_confirmation_is_bound_to_the_original_motion`](GCWM/tests/test_empty_recovery.py)、[`test_open_after_loss_requires_matching_visual_verdict_and_clear`](GCWM/tests/test_empty_recovery.py)。从接近闭合到实测止点时，先前的近闭提醒不再阻止新的掉件复核。夹距保持不变时仍去重。[`test_measured_stop_after_narrowing_gets_one_new_review`](GCWM/tests/test_empty_recovery.py)。

- **2026-12-14 · v118 Bug 修复** 经确认的长行程配合可用新的局部双点证据复核释放。当前开度、未完成的合法行程和支撑复核继续有效。离位后不允许用旧标记继续张开。[`test_verified_travel_accepts_local_support_for_same_fit`](GCWM/tests/test_travel_contact.py)、[`test_preview_preserves_unfinished_approved_stroke`](GCWM/tests/test_release_preview.py)、[`test_missing_seat_after_departure_blocks_open_in_both_previews`](GCWM/tests/test_release_preview.py)。

- **2026-12-14 · v118 Bug 修复** 撤离途中提前张爪仍是零步拒绝。有有效短退实测时，暂停回包显示原轴实退量与净空要求，避免重复请求接触复核。出现新疑点仍走接触复核。[`test_short_exit_pause_reports_only_current_measured_clearance`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v118** 部分释放后有充分实测撤离依据时可在新位置完成张开。尚未脱离、刚清除标记或有新的滑移疑点时仍需复核。不自动张爪。[`test_remeasured_grasp_can_exit_but_new_slip_stops_it`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v116** 局部释放后，即使清过载荷，也要在实测退出后才能解除旧支撑复核。仍在原位继续张开、测量存疑时仍需新证据。[`test_partial_release_requires_real_separation`](GCWM/tests/test_withdrawal.py)。

- **v103** `gap_mm` 表示两指总间隙，保留 `opening`。自建环境按实测关节估距，官方控制反馈仅用于估计接触宽度。
- **v107–v108** 双手独立保存开度目标，`KEEP` 继续未完成行程，回包丢失按手核对实测值。规划开口按进入路径最宽处上界和两侧对中余量确定，兼顾指外侧避障。
- **v109、v112–v113** 精细松爪前核对当步接触证据，插入后逐点检查支撑。撤手前须完成要求的张爪行程，全开后清理旧抓持记录。
- **v114** 普通平面放置可凭清晰的当前头图、分离支撑标记和远缘证据原位松爪。配合、插入、交接或遮挡仍需腕图复核。
- **v114 修复 · 2026-12-13** 按反馈开度、上次目标和新目标判断是否收窄。已移动后即使首次发 `OPEN`，也需在收窄前核对当前指垫和目标夹距。普通放置暂停后，重复旧开度也须重新通过支撑检查。
- **v114 授权修复 · 2026-12-13** 同位冲突后，在新的 Python 调用里也不能直接闭爪或借 `OPEN` 收窄。复测通过后允许原位闭爪。[`test_zero_step_refusal_invalidates_grasp_across_python_calls`](GCWM/tests/test_robodojo_colour.py)。
- **v114 追加修复 · 2026-12-13** 未下发的夹距提议不代表实际夹持条件。原抓取仍成立时，被拒的收窄提议不会取消原授权。若同一请求同时提交矛盾测量，则下次闭爪必须先补测。[`test_grasp_measurement_precedes_narrowing_refusal`](GCWM/tests/test_robodojo_colour.py)。
- **v114 复核 · 2026-12-13** 动作结果未知时禁止用旧反馈判定开度变化方向。刷新后仍按实际开度与已有目标区分继续张开和收窄。[`test_grip_uses_current_opening_after_lost_reply_or_history`](GCWM/tests/test_robodojo_colour.py)。
- **v115 · 2026-12-13** 运动中夹爪暂未到位时仍覆盖当前到目标的整段行程，碰撞边界不能仅按目标值收缩。 [`test_unsettled_jaw_preserves_both_ends_and_interior_of_stroke`](GCWM/tests/test_hand_envelope.py)。
- **回归约束** 保留正常开度续行，多点松爪不得只验证第一点。[`test_short_paired_move_keeps_opening_during_next_approach`](GCWM/tests/test_robodojo_motion.py)、[`test_release_after_advance_verifies_each_named_support_before_opening`](GCWM/tests/test_robodojo_colour.py)。 [`test_positive_setpoint_uses_requested_gap_even_after_visual_approval`](GCWM/tests/test_robodojo_colour.py)、[`test_paused_setpoint_needs_new_evidence_even_for_an_immediate_retry`](GCWM/tests/test_flat_release.py)。

<a id="robo-grasp_check"></a>

### `robo.grasp_check`

`robo.grasp_check(arm, *, step=None, camera=None, pads=None, depth=None, aligned=None, cancel=False, grasp=None) -> dict`

- **2026-12-22 · Lite v127 Bug 修复**　实测夹距塌缩后重新定宽入位时，读取新端点的指垫证据。原位部分松爪仍保留旧抓持周期。见 [`test_new_sized_pick_uses_current_pad_report_after_collapse`](GCWM/tests/test_pick_reentry.py)。

- **2026-12-22 · Lite v126**　取消抓取质量对入位和闭爪的强制授权。宽度、深度、对中和标注有疑问时返回 `grasp_warnings`，`ready` 只描述复核结果。取消、未做或未通过复核均可尝试。单臂、双臂、分段和搬运预检继续核对实际开合扫掠、碰撞与关节限位。见 [`test_lite_close_requires_consistent_geometry`](GCWM/tests/test_lite_motion.py)、[`test_lite_distinguishes_geometry_from_grasp_and_stationary_commands`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-20 · Lite v126 · 决策反馈**　闭爪后返回的 ready 只用于闭爪前校验。增加 ready_scope、follow_status 与 review_first，按 phase 区分试提、待复核、已掉件和释放。原有字段和读写权限保持不变。见 [`test_post_close_never_grants_carry_or_treats_every_phase_as_failure`](GCWM/tests/test_lite_grip_feedback.py)。

**2026-12-19 · Lite v126**　显式指端浅夹不继承常规测量入位的自动确认。用当前图像核对两侧接触和重叠，闭爪后建议短距离试提。稳定夹持仍可复用测量。见 [`test_fingertip_trial_needs_current_pad_evidence`](GCWM/tests/test_fingertip_trial.py)、[`test_fingertip_cannot_borrow_prior_measured_authorization`](GCWM/tests/test_fingertip_trial.py)。

- **2026-12-18 · Lite v125 提示**　闭爪后的 `post_close` 是只读报告。原注释易被理解为能直接确认抓稳，现说明用试提观察跟随情况。见 [`test_lite_pick_phase_is_read_only_after_closure`](GCWM/tests/test_lite_grasp_phase.py)。

- **2026-12-18 · Lite v125**　入位检查的 `status='ready'` 同时返回 `ready=True`。闭爪后查询返回 `status='post_close'`、`ready=False`、`phase` 和后续建议。只读当前手的抓持周期，夹爪停止不能证明物体跟手。见 [`test_lite_pick_phase_is_read_only_after_closure`](GCWM/tests/test_lite_grasp_phase.py)。

- **2026-12-17 · Lite v125 Bug 修复**　两点抓取的接触点都在稳定区内，只有深度或横向误差带越界且越界量不超过 1 mm 时，返回 `ready`，在 `grasp_warnings` 中按左右手提示，由主模型结合图像判断。误差带覆盖整个对应区间、点位越界、对置矛盾、夹距不足或平面接触面积不足仍拦截。见 [`test_lite_live_margin_after_entry_and_new_contradiction`](GCWM/tests/test_lite_motion.py)、[`test_lite_pad_margin_is_advisory_only_for_nominal_fit`](GCWM/tests/test_grasp_geometry.py)。
- **2026-12-17 · Lite v125 精简校验**　到达实测抓取位且几何有效时可省去重复的指垫描述，返回 `basis=measured_geometry`。视觉复核省略步号时按当前已送达画面核对，显式否定和矛盾几何仍阻止闭爪。见 [`test_lite_geometry_replaces_only_redundant_pad_text`](GCWM/tests/test_lite_motion.py)、[`test_lite_omitted_step_still_requires_current_delivered_camera`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v125**　Lite 在有保护盒且另一手已持物时提示比较双持路线、落位和出口。只提供规划建议，保留双臂并行。见 [`test_second_pickup_is_advisory_and_refers_to_loaded_hand`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · Lite**　已实测到位、抓点有效且未要求视觉复核时省去描述。已请求的复核或存在矛盾仍须处理。见 [`test_lite_close_requires_consistent_geometry`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v122 迭代 7**　同一段 Python 同时确认抓点与闭爪时，原先在确认之后才收到接触提示。对已到位且显式提交抓点和目标的入位动作，提前随回包提示检查两指和静止闭爪的独立接触声明。只引用明确登记的接触部件，换盒、离位和端点改变使旧提示失效。没有自动填入接触或授予闭爪权限。见 [`test_advertise_contact_on_actual_entry_before_same_cell_closure`](GCWM/tests/test_iteration.py)、[`test_no_entry_hint_for_unrelated_or_obsolete_contacts`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v122 迭代 3**　在场景有保护盒时，随 `ready` 提醒当前证据和单次动作的接触声明分别检查。入位例外不继承。闭合结果未确认夹持时，图谱提醒先检查目标和邻居。见 [`test_ready_is_not_contact_permission_and_unconfirmed_closure_is_reported`](GCWM/tests/test_iteration.py)、[`test_confirmed_closure_clears_ready_hint`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v122**　记录缺少抓取证据的重复尝试，参数格式错误不计入。通过后单独结束抓取补证，不清除其他用途记录。见 [`test_repeated_check_recovery_keeps_authority_separate`](GCWM/tests/test_strategy_memory.py)。

- **2026-12-15 · v118 Bug 修复**　原先取消抓取后定宽撤离被当作新入位。允许未闭爪的手保持开度和姿态沿刚完成的直线入位原路退出。取消不恢复闭爪许可，仍检查路径障碍。[`test_cancelled_grasp_can_only_reverse_the_measured_entry`](GCWM/tests/test_empty_recovery.py)、[`test_reversing_empty_entry_still_checks_collisions`](GCWM/tests/test_empty_recovery.py)。

- **2026-12-14 · v116** 取消抓取不再抹掉已验证释放的退出条件。保持夹距直退可行，旋转和侧向进场不能借用该许可，下一次闭合仍需新证据。[`test_cancelled_pick_preserves_only_the_verified_exit`](GCWM/tests/test_withdrawal.py)。

- **v107** 显式启用或执行定开度张爪后，闭爪或继续收窄前核对当前已送达画面的两侧指垫与重叠深度。纯参数格式错误可在同一有效观测上订正。
- **v114** `grasp` 用两个世界坐标接触点（米）及宽度上界、误差（毫米）描述抓取。预检和下发前检查计划姿态，闭爪前按实测姿态及开度复核。两点须分处闭合轴两侧，扣除误差后仍落在沿指 −10 至 +5 mm、横向 ±8 mm 的指垫区域。
- **v114** 所需夹距为 `max(宽度上界, 两点沿闭合轴的投影间距) + 2 × (偏心量 + 误差)`。试提仍须确认负载跟手。
- **v114 修复 · 2026-12-13** 先移动再登记不能丢失入位状态。取消计划会撤销证据，已执行的部分夹距仍有效。未通过的几何不能作为纠偏参照。文字确认不补足缺失的几何。
- **v114 授权修复 · 2026-12-13** 显式测量与当前姿态冲突时，已有授权和旧接触点同时失效。首次遇到矛盾的普通手也须补测。只重填文字、等待、原地取消都不能解除冲突。可用有效几何与当前画面恢复，放弃后离开原抓取位不会把局部限制带到无关操作。[`test_cancel_cannot_erase_unresolved_grasp_at_same_pose`](GCWM/tests/test_robodojo_colour.py)、[`test_abandoning_disputed_grasp_allows_unrelated_free_motion`](GCWM/tests/test_robodojo_colour.py)。
- **v114 追加修复 · 2026-12-13** 即使动作最终提示的是夹距或对侧错误，已确认的同位矛盾仍须用有效几何及当前画面重新核对。只有文字确认不能恢复授权。[`test_grasp_measurement_precedes_narrowing_refusal`](GCWM/tests/test_robodojo_colour.py)。
- **v115 · 2026-12-13** 可选 `grasp.surface_mm=dict(along=[dx,dy,dz], height=h)` 表示两侧实测平面的共同范围。`contacts` 取两侧近沿中点（世界米），`along` 是从近到远的世界向量，`height` 为完整横向高度（均为毫米）。按当前手姿重投影后检查共同重叠、夹距和误差。缺少面数据仍用原点对规则。 [`test_shallow_contact_uses_common_support_in_measured_world_frame`](GCWM/tests/test_grasp_surface.py)。 [`test_shallow_patch_rejects_unstable_face_or_depth`](GCWM/tests/test_grasp_surface.py)。
- **回归约束** 路径无碰撞仍可能深度或夹距不足，双臂闭爪前任一手实测不符均应暂停。[`test_rack_front_edge_and_narrow_entry_fail_for_distinct_reasons`](GCWM/tests/test_grasp_geometry.py)、[`test_grasp_rechecked_at_actual_pose_before_any_hand_closes`](GCWM/tests/test_robodojo_colour.py)。 [`test_late_open_never_squeezes_before_geometry`](GCWM/tests/test_robodojo_colour.py)、[`test_missing_entry_geometry_stops_both_arms_before_motion`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-contact_check"></a>

### `robo.contact_check`

`robo.contact_check(arm, purpose, *, step=None, camera=None, edges=None, flat_support=False) -> dict`

- **2026-12-19 · Lite v126 Bug 修复**　确认掉件后沿用已脱手回包，不再要求给空手补支撑点。没有分离证据的保留原复核。见 [`test_corroborated_controller_drop_clears_only_this_pickup`](GCWM/tests/test_lite_cleared_loss.py)。

- **2026-12-19 · Lite v126 Bug 修复**　空手已确认并完成旧载荷清理后，即使继续查询释放证据也不会恢复旧的持物限制。没有测到支撑时复核仍可为 uncertain。见 [`test_lite_loss_survives_settling_until_fresh_separation`](GCWM/tests/test_lite_retention.py)。

- **2026-12-18 · Lite v125 Bug 修复**　接触标记与预检入口不符时，随当前回包补充入口来源、相机、最近标记的偏差与允许值。相同物理状态、手和入口在引导图送达后去重。投影仅用于定位，不能填作观测。见 [`test_lite_contact_guide_is_advisory_and_deduplicated_on_delivery`](GCWM/tests/test_lite_contact_guide.py)、[`test_lite_contact_guide_does_not_skip_queued_python`](GCWM/tests/test_lite_contact_guide.py)。

- **2026-12-18 · Lite v125**　`edges` 可传入批量测量的具名标点结果。按原相机与步号复核，不从间距推断接触。见 [`test_named_marks_reuse_one_source_without_inferring_contact`](GCWM/tests/test_visual_batch.py)。

- **2026-12-17 · Lite v125 Bug 修复**　已完成释放后重复复核支撑，返回 `uncertain` 和 `contact_verified=False`，不再让已撤离的空手补接触证明。未确认释放或正在交接的手仍按原规则检查。见 [`test_lite_cleanup_after_measured_exit_does_not_rearm_support`](GCWM/tests/test_lite_release_flow.py)。
- **2026-12-17 · Lite v125 精简校验**　可选标点不完整返回 `uncertain` 和 `contact_verified=False`，不暂停同轮代码，不授予无测量插入许可。实测入座偏移仍暂停。见 [`test_lite_incomplete_optional_contact_marks_do_not_cancel_a_release`](GCWM/tests/test_lite_release_flow.py)、[`test_release_compares_distinct_features_after_partial_opening`](GCWM/tests/test_lite_seating.py)。

- **2026-12-17 · v125 精简与修复**　原位刷新有效标点曾消耗已测的试松参照，现保留起点。入座未知不能证明脱离，仍按实际开度、姿态和撤离距离判断。短退途中请求复核时返回剩余间隙，保留已走距离。证据矛盾、滑移和载荷变化仍撤销许可。见 [`test_partial_release_review_then_withdrawal`](GCWM/tests/test_withdrawal.py)、[`test_recheck_during_short_retreat_neither_opens_nor_loses_progress`](GCWM/tests/test_withdrawal.py)。

- **2026-12-17 · v125 修复**　`ready` 不能证明入座。`contact_verified` 表明标记通过。Lite 试松后相对稳定、明确滑移、未定时 `seating_confirmed` 分别返回 True、False、None。平面放置不因此强制复核。见 [`test_contact_and_seating_evidence_are_reported_independently`](GCWM/tests/test_v125_outcome_fields.py)、[`test_flat_support_is_usable_without_asserting_a_seated_fit`](GCWM/tests/test_v125_outcome_fields.py)、[`test_contact_fields_reach_the_agent_with_compact_feedback`](GCWM/tests/test_v125_outcome_fields.py)。

- **2026-12-16 · v125**　Lite 精细配合的 `release` 返回 `seat`。`ready` 只描述接触证据。原地分段卸力前后可用同一固定视角的 `load`、`support` 特征检查相对变化。明确漂移时暂停继续开爪，普通平放不触发。见 [`test_release_compares_distinct_features_after_partial_opening`](GCWM/tests/test_lite_seating.py)。

- **2026-12-16 · Lite**　已完整测量的推进无需另填入口，主动申请后失败的复核仍有效。见 [`test_lite_current_measured_insert_supersedes_incomplete_marks`](GCWM/tests/test_lite_motion.py)。

**2026-12-16 · v122 · 迭代 16**　工作手 TCP 出画时区分尖端投影出画和缺少有效尖端投影。两者仍暂停，未登记时不推断尖端可见性。见 [`test_contact_check_needs_current_delivered_view_and_all_edges`](GCWM/tests/test_robodojo_colour.py)。

**2026-12-16 · v122 · 迭代 10**　平面支撑复核按现有载荷姿态求视线交点。世界盒只旋转自身的轴，偏心向量仍按 TCP 旋转。局部载荷与标点不符时提醒复查坐标系。[`test_tilted_grasp_turns_the_entire_offset_box_about_the_tcp`](GCWM/tests/test_world_payload_contact.py)。

- **2026-12-16 · v122**　拒绝直接回填公开投影作可见接触边。跟踪同一只手、用途和抓持周期的缺证情况，同端点第二次或持续抓持第四次提示。真实可见入口仍可配合可信尖端继续推进。见 [`test_registered_tip_and_real_contact_can_advance`](GCWM/tests/test_projection_provenance.py)。

- **2026-12-14 · v118 Bug 修复** 过去只提示重新标点。现在按实际失败的配合点提示原入口 E。只有已验证的连续单点推进才可附前端 F 和握持处支撑 S，两者需在同一图上独立标注。离位或滑移导致支撑失效时，优先反馈阻塞原因。原图、容差和通过条件不变。[`test_named_guide_refers_only_to_the_failed_pair`](GCWM/tests/test_contact_guide.py)、[`test_guide_never_changes_the_contact_decision`](GCWM/tests/test_contact_guide.py)。

- **2026-12-14 · v118 Bug 修复** 此前长行程末端始终要求再次标出最初入口。对已成功直接推进、同一配合且抓持和腕姿连续的单点操作，允许在同一张已送达的当前图上分别标出前端和握持处沿轴支撑。两点必须能独立匹配。原入口仍可用，单一后挡、重复点、浅插、多对或滑移均不能走这条替代路径。[`test_verified_travel_accepts_local_support_for_same_fit`](GCWM/tests/test_travel_contact.py)、[`test_local_support_requires_two_independent_current_points`](GCWM/tests/test_travel_contact.py)、[`test_local_travel_support_cannot_survive_leaving_and_returning`](GCWM/tests/test_travel_contact.py)。

- **2026-12-14 · v116** 新接触检查会覆盖之前的退出依据。失败的复核不会解除精细释放保护。[`test_partial_release_requires_real_separation`](GCWM/tests/test_withdrawal.py)。

- **v109** `purpose` 只接受 `insert` 或 `release`。精细接触须用已送达的当前对侧腕图，标出全部接触边。
- **v111、v112** 先核对工作区、标记间距和位置，再按名称核对每个已知入口或支撑点的投影。尖端与入口真实重合须有独立参照。
- **v113** 保存成功推进时的入口直到完全释放。离位、滑移待查、支撑证据不符时撤销松爪授权，部分张爪后也要复核。
- **v114** 仅无遮挡的普通平面放置可显式用 `flat_support=True` 和 `cam_head` 原位松爪。当步标出至少两处独立支撑边并包含远缘，下发时复核。精细配合和交接不能借此放行，标记几何不能证明承力。
- **v114 修复 · 2026-12-13** 普通与精细释放都在复核失败或等待新证据时暂停。即使没有装配入口记录，也撤销剩余目标和旧授权。
- **v115 · 2026-12-13** 取代对侧腕优先和普通平放只认头图的规定。`camera` 可为单个相机名，或与 `edges` 同键的逐点相机映射。只用已送达的同一步画面，按每个点的相机投影核对。普通平放显式传 `flat_support=True`，至少标两处可见支撑边，包含远侧。同一接触换视角不能重复计数。载荷用随手旋转的包围盒约束，排除只擦过夹持点上方的视线。保留原单对侧腕调用。精细配合仍逐一核验已登记的入口，交接、滑移及分段松爪仍有单独检查。几何检查不判定是否实际承力。
- **取景回归** [`test_flat_release_uses_working_views_without_moving_observer`](GCWM/tests/test_flat_release.py)、[`test_split_support_rejects_bad_evidence_without_preserving_open`](GCWM/tests/test_flat_release.py)、[`test_wrist_mark_above_support_cannot_use_oversized_load_sphere`](GCWM/tests/test_flat_release.py)、[`test_contact_sources_preserve_each_insertion_and_release_pair`](GCWM/tests/test_robodojo_colour.py)。
- **回归约束** 第二个支撑点也必须正确，普通支撑不能替代配合检查。[`test_release_after_advance_verifies_each_named_support_before_opening`](GCWM/tests/test_robodojo_colour.py)、[`test_flat_release_cannot_replace_fit_checks_even_without_motion`](GCWM/tests/test_flat_release.py)。 [`test_failed_flat_check_freezes_all_followup_frames`](GCWM/tests/test_flat_release.py)、[`test_paused_setpoint_needs_new_evidence_even_for_an_immediate_retry`](GCWM/tests/test_flat_release.py)。

<a id="robo-wait"></a>

### `robo.wait`

`robo.wait(steps: int = 1) -> dict`

- **2026-12-22 · Lite v126 修订**　替代下条的仅提示行为。持物且维持夹持时，实测夹距从大于 3 mm 降至 1 mm 以内，或腕图连续同向明显偏移，停止本次动作及同轮后续代码，返回 `suspected drop: left` 或 `suspected drop: right`。同样覆盖单臂、双臂、对侧调爪和归位。主动开爪、指令归零、单帧异常不触发。下一轮允许自主继续。见 [`test_lite_drop_interrupts_once_and_returns_control`](GCWM/tests/test_lite_retention.py)、[`test_lite_wrist_drop_requires_sustained_displacement_without_joint_feedback`](GCWM/tests/test_lite_retention.py)、[`test_stop_pair_on_actual_gap_collapse_including_held_arm`](GCWM/tests/test_retention_watch.py)。

- **2026-12-22 · Lite v126**　等待、移动和归位期间继续记录滑移及夹距归零，提示保留在抓持监测反馈中。单凭这些信号不终止命令，也不推定已经卸载。见 [`test_lite_loss_survives_settling_until_fresh_separation`](GCWM/tests/test_lite_retention.py)。

- **2026-12-19 · Lite v126 Bug 修复**　完全张爪或撤离后的动作反馈可附 `settle_option`，由调用者选择短等再看新帧。等待时仅复用已释放、全开且静止的空手指与原保护盒的既有重叠，每步复检，手掌、另一障碍、载荷和新行程照常检查。见 [`test_settle_option_and_new_frame_via_lite`](GCWM/tests/test_lite_settle.py)、[`test_wait_keeps_other_collision_checks`](GCWM/tests/test_lite_settle.py)、[`test_released_static_wait_does_not_authorize_motion`](GCWM/tests/test_lite_settle.py)。

- **2026-12-19 · Lite v126 Bug 修复**　等待期间持续实测零夹距时保留同次掉件证据。等待本身不解除持物保护。见 [`test_lite_loss_survives_settling_until_fresh_separation`](GCWM/tests/test_lite_retention.py)。

- **2026-12-16 · v125**　持物腕图相对位移连续同向增大时可提早提示抓持复核。保持原有夹距监测，单帧抖动不触发新增判断。见 [`test_wrist_progressive_drift_uses_three_consistent_samples`](GCWM/tests/test_lite_retention.py)。

- **2026-12-16 · v123 Bug 修复**　清空登记盒后，原地等待仍检查实测桌面余量。见 [`test_table_margin_single_arm_requires_keep_even_without_scene`](GCWM/tests/test_robodojo_motion.py)。

**2026-12-15 · v120**　等待时逐步检查已知持物手。视觉复核跨短调用保留参照，遮挡或单帧异常不会判为掉落。

- **2026-12-14 · v116** 等待期间若已验收的必要手部终态发生变化，会要求重新验收，沿用原动作归属。[`test_wait_reopens_only_final_state_and_preserves_action_owner`](GCWM/tests/test_maintained_outcomes.py)。

- **v107** 等待时保持双臂关节与各自夹爪指令，正常情况下未完成的开度目标会继续执行。返回实际 `steps_used` 和 `truncated`。
- **v113** 插入后检测到滑移、尖端存疑或支撑复核失败时撤销剩余张爪行程。等待或移动观察腕均保持暂停时的实测开度，复核后须显式续开。
- **v114 修复 · 2026-12-13** 普通放置复核失败后保持实测开度，夹爪容差内未走完的部分行程也必须停止。复核成功后显式重发才可恢复。
- **v114 复核 · 2026-12-13** 未知动作之后，即使只等待或操作另一手，也要在继续执行前取得最新状态。读取失败不推进，恢复后可重试。[`test_unknown_motion_requires_successful_refresh_before_wait`](GCWM/tests/test_robodojo_colour.py)。
- **v115 · 2026-12-13** 等待时也根据反馈类型检查未完成的夹爪行程。实测读数缺失不能产生额外通行空间。 [`test_unavailable_joint_measurement_never_creates_clearance`](GCWM/tests/test_hand_envelope.py)。
- **回归约束** 正常等待可继续张爪，暂停后不得因等待恢复。[`test_speed_opening_and_wait_via_policy`](GCWM/tests/test_robodojo_colour.py)、[`test_rejected_support_stops_unfinished_release`](GCWM/tests/test_robodojo_colour.py)。 [`test_failed_flat_check_freezes_all_followup_frames`](GCWM/tests/test_flat_release.py)、[`test_uninterrupted_ordinary_open_can_repeat_its_setpoint`](GCWM/tests/test_flat_release.py)。

<a id="robo-hold"></a>

### `robo.hold`

`robo.hold(arm: str, *, active: bool = True) -> dict`

**2026-12-15 · v120**　支持关系随场景版本记录。保持支撑时监测夹持状态。

- **2026-12-14 · v118** 显式承托时不按空爪推送清除负载。历史闭爪曾夹到物体，随后实测退离的情形可单独处理。[`test_only_measured_empty_pad_push_can_open_after_retreat`](GCWM/tests/test_withdrawal.py)。

- **v105** 明确单手承托配合另一手操作，双手共同承重按 Carry 规划。登记或取消承托不推进仿真，承托手可通过 `move_both` 配合 `KEEP` 搬运。
- **v106** 排除已承托或登记负载的观察腕候选，避免为取景移动承托手。
- **v114 修复 · 2026-12-13** 松爪暂停时，保持指令中缓存的开度也跟随实测值，避免观察臂动作恢复旧目标。
- **回归约束** 保持承托时仍可配合另一手运动，保持夹持指令。[`test_hold_can_carry_during_partner_motion`](GCWM/tests/test_robodojo_colour.py)。 [`test_failed_flat_check_freezes_all_followup_frames`](GCWM/tests/test_flat_release.py)。

<a id="robo-transfer"></a>

### `robo.transfer`

`robo.transfer(giver: str, stage: str, pose: dict | None = None, *, opening: float | None = None, gap_mm: float | None = None, evidence: str = '', confirmed: bool = False, preview: bool = False, contact: dict | None = None) -> DualMove | dict`

- **2026-12-22 · Lite v126**　接近只检查已请求的移动并返回 `scope=approach_only`。可选的完整规划仍检查闭爪和后续路径。交接记录、接收端偏差或缺少支持证据不再拒绝释放。见 [`test_lite_transfer_is_independent_of_handoff_permission`](GCWM/tests/test_transfer_preflight.py)、[`test_transfer_advice_never_overrules_ordinary_routes_or_solve`](GCWM/tests/test_relay_preview.py)。

- **2026-12-21 · Lite v126**　向普通候选开放接收端位置与闭爪扫掠的同一套计算，提前提示可选的 `plan`。接收端合格只代表该段几何符合要求，交出手撤离和接收手后续路径仍以完整预检为准。见 [`test_ordinary_preview_reports_only_transfer_endpoint_geometry`](GCWM/tests/test_relay_preview.py)。

- **2026-12-21 · v126**　原先 `approach` 预检只覆盖接近和闭爪空间。已持物时可用 `transfer(giver, 'plan', plan, preview=True)` 预演后续路线。`plan` 使用 `held_span_mm`、接收手 `approach`、交出手 `withdraw`、接收手 `carry` 和 `retreat`。在 `carry` 里给出需要的腕姿、入口和插入路点。检查两手换载、撤离和后续几何，`receiver_transport_checked=True` 表示已检查至最后撤手。仅用于规划，不证明抓持、入座或放手成功。保留原分阶段执行方式。见 [`test_held_transfer_uses_registered_axes_and_projects_both_exits`](GCWM/tests/test_relay_preview.py)、[`test_held_transfer_reports_unreachable_after_handover`](GCWM/tests/test_relay_preview.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　原先在尝试释放后才暴露交出手复核条件。现在闭合后按交接状态区分接收手支撑证据、交出手检查和接触对象，给出当前端点和建议相机。松开后提示复核分离及退路。预检、旧记录或无此要求的动作不会获得释放授权。见 [`test_transfer_close_reports_actual_giver_check_and_keeps_motion`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-20 · Lite v126**　可能需要换手且接收手空闲时，搬运预检按对象首次提示优先比较直接交接。沿用原五阶段技能，仍可选择中转，预检不会触发真实松爪。见 [`test_legacy_approach_unchanged_and_lite_invitation_once`](GCWM/tests/test_relay_preview.py)。

**2026-12-15 · v120**　交接时两个抓持周期可指向同一实体。释放后关闭原持手关系，旧姿态需要复核。

- **v10.2.1、v103** 分阶段交接，接手按目标夹距接近，核对指垫与可夹持部位。确认接手闭合和承重后交出手才能松开，部分松开时先确认指垫脱离再撤手。
- **v107、v113** 显式预检共用搜索预算。前置动作尚未完成可预查几何并返回 `prerequisite`。已有闭合或释放记录过期时，预检与执行均拒绝继续，阶段之间只做静态观察。
- **回归约束** 几何预检不能代替交接证据，接手转腕后旧闭合记录失效。[`test_preview_before_grasp_keeps_geometry_only_planning`](GCWM/tests/test_transfer_preflight.py)、[`test_receiver_wrist_motion_expires_close_before_release_preview`](GCWM/tests/test_transfer_preflight.py)。

<a id="robo-handoff"></a>

### `robo.handoff`

`robo.handoff(giver: str, stage: str, pose: dict | None = None, *, opening: float | None = None, gap_mm: float | None = None, evidence: str = '', confirmed: bool = False, preview: bool = False, contact: dict | None = None) -> DualMove | dict`

- **v114 兼容入口** 沿用 `robo.transfer`，旧脚本与新入口共用实现和证据。
- **回归约束** 不能绕过接收端接触和交出端支撑条件。[`test_handoff_approach_checks_contact_and_rejects_overlapping_tips`](GCWM/tests/test_robodojo_colour.py)。

## 预检、布局与回零

<a id="robo-preview_both"></a>

### `robo.preview_both`

`robo.preview_both(left: dict, right: dict, *, contact: dict | None = None) -> dict`

**v127** Lite 登记载荷的张爪可行性只说明手部运动。指定载荷接触且双方都有可辨认的分层结构时，补充动作前的相对倾角、偏心和层间距。该估计不判定稳定支撑。[`test_world_proxy_from_wrist_and_registered_sections_is_advisory`](GCWM/tests/test_placement_geometry.py)

- **2026-12-22 · Lite v127**　仅一臂移动且另一臂关节和夹持指令保持时，静止载荷与原障碍的既有接触按起点复核。新接触、对侧干涉或静止臂偏移仍按原逻辑处理。见 [`test_keep_load_support_during_opposite_motion_only`](GCWM/tests/test_stationary_contacts.py)。

- **2026-12-22 · Lite v127 Bug 修复**　持物手的载荷或夹爪在直运中受阻时，备选绕行考虑手掌、腕相机和载荷相对位置，用原碰撞与到位检查复核所有路段。原请求保持原判定。见 [`test_carry_can_go_around_a_tall_obstruction_when_lift_fails`](GCWM/tests/test_route_options.py)。

- **2026-12-22 · Lite v127 Bug 修复**　登记载荷的自由移动预检可给出 `height_check` 与独立的 `route_option`。单轴同姿扫描若从成功连续转为失败，摘要给出相邻的 TCP 坐标和原因，不推断未测位置。见 [`test_default_lite_reply_shows_boundary_without_motion`](GCWM/tests/test_sweep_feedback.py)。

- **2026-12-21 · Lite v126**　若接收手给出抓点并声明接触静止对侧手的已登记载荷，普通预检可附带 `transfer_check`。接收端误差与闭爪净空不改变普通移动的 `feasible` 和 `predicted_reached`。见 [`test_ordinary_preview_reports_only_transfer_endpoint_geometry`](GCWM/tests/test_relay_preview.py)。

- **2026-12-21 · Lite v126**　若接收误差超过交接要求，`optional_pitch` 可提供小幅俯仰调整。只报告保留抓点和路径、满足原姿态容差且通过接收和闭爪预检的备选。不替换请求，不代为执行。见 [`test_only_offer_pitch_that_passes_real_transfer_within_original_pose_tolerance`](GCWM/tests/test_relay_preview.py)。

- **2026-12-21 · v126**　复用[空爪撤手判定](#robo-move_both)，不再将已脱离的物体平移扫过支撑面。仍检查双臂、夹爪、载荷与所有静态障碍。

- **2026-12-21 · Lite v126**　固定提示与试推建议同步。接触响应不明确时可先试推约 20 mm，允许更长行程。有跟踪结果时查看位移和转角。见 [`test_slide_trial_is_optional_in_the_delivered_guide`](GCWM/tests/test_lite_prompt.py)。
- **2026-12-21 · v126**　长距离新接触可行时用 `slide_advice` 提供可选试移建议。继续检查实际接触、手腕、碰撞与到位。见 [`test_slide_continuation_keeps_predictions_local`](GCWM/tests/test_slide_motion.py)。
- **2026-12-20 · Lite v126 · 决策反馈**　同一端点单手抓持存疑时，可为独立的另一手单独预检。候选失效、共同载荷或证据不足时不拆分。见 [`test_stationary_option_does_not_guess_a_safe_load_split`](GCWM/tests/test_lite_transport_options.py)。

- **2026-12-20 · Lite v126**　Lite 在单臂慢速路线通过后，可返回 `pace_option`。仅在较快轨迹复查通过后提示该段预计目标数，失败时保留原预检。见 [`test_advice_dropped_if_faster_sweep_fails`](GCWM/tests/test_motion_pace.py)。

**2026-12-19 · Lite v126**　此前深度超出稳定区只有拒绝原因。对双侧标点仍在指端、宽度和横向余量足够、另一臂保持的入位，路径和闭爪扫掠都通过才提示 `fingertip_trial`。原结果及候选顺序不变，调用者可显式将 `fingertip=True` 放入 `grasp` 重试。见 [`test_previews_offer_only_a_checked_fingertip_trial`](GCWM/tests/test_fingertip_trial.py)、[`test_blocked_closing_sweep_gets_no_fingertip_offer`](GCWM/tests/test_fingertip_trial.py)。

- **2026-12-18 · Lite v125 Bug 修复**　同一物理状态下，按手臂、起始关节、目标变换和求解参数复用逆解与直线路径。每次仍重查载荷、碰撞、接触和到位。循环预检在 Python 回包的 preview_summary 汇总各类结果，只有全部被查候选都有同手、同段、同一入位条件时才提示共同原因。见 [`test_common_condition_survives_mixed_preview_failures`](GCWM/tests/test_lite_candidate_feedback.py)、[`test_native_lite_cache_saves_ik_only`](GCWM/tests/test_lite_candidate_feedback.py)。

- **2026-12-18 · Lite v125 Bug 修复**　支持声明接触的接口在碰撞时可附 `collision.contact_candidate`、`contact_note`。根据实际碰撞部件生成当前段的参数，交接使用接收手指与对侧载荷。调用方需核对意图、接触起点及范围，显式传入 `contact` 再预检。已有接触声明、手臂或掌部碰撞、需澄清的测量边界均不自动建议改写。碰撞判定和授权不变。见 [`test_receiver_closure_suggests_fingers_not_carrier_and_never_grants_contact`](GCWM/tests/test_contact_candidate.py)、[`test_payload_contact_with_scene_obstacle_does_not_infer_identity_from_display_name`](GCWM/tests/test_contact_candidate.py)、[`test_no_candidate_for_unpermitted_or_disputed_contact`](GCWM/tests/test_contact_candidate.py)。

- **2026-12-18 · Lite v125**　普通预检仍逐次给出邻近姿态建议。仅在批量求解中，把不可达建议延后至整批未通过时，至多计算一次。所有候选的原始位姿、路径、限位、到位容差与碰撞检查不变。见 [`test_lazy_alternatives_use_one_snapshot_and_cannot_select_a_move`](GCWM/tests/test_batch_ik.py)、[`test_projected_failures_and_executions_cannot_mark_live_pruning`](GCWM/tests/test_batch_ik.py)。

- **2026-12-18 · Lite v125 Bug 修复**　已脱离后续退不再误报缺少新抓点。仍有载荷记录时，原本会被定宽入位拦截的 KEEP 改为提示核对支撑、分离和实测开度，确认释放后可比较归位预检。保持拒绝及碰撞原因。见 [`test_lite_retained_load_allows_retreat`](GCWM/tests/test_lite_exit_continuation.py)。

- **2026-12-18 · Lite v125 Bug 修复**　仅因显式传入当前 `xyz` 而多要求接触标记的问题已修复。原位张爪继续检查扫掠碰撞，实际收窄不享受释放条件。见 [`test_lite_stationary_open_matches_gripper_only`](GCWM/tests/test_lite_stationary_open.py)、[`test_lite_stationary_open_keeps_collision_and_narrowing_guards`](GCWM/tests/test_lite_stationary_open.py)。

- **2026-12-17 · v125**　原碰撞文本之外，抓取失败时附可用的 `grasp_constraints`，分别标明参考位姿、轴、所需间距和前移范围。仅有宽度矛盾时不推断安全进深。见 [`test_narrow_gap_does_not_infer_a_safe_depth`](GCWM/tests/test_grasp_constraints.py)。

- **2026-12-17 · Lite v125 Bug 修复**　入位和闭爪预检按实测或预计指垫位置判断。轻微触边在 `grasp_warnings` 里说明，另一指不合格仍拒绝。已释放空爪清理后预检和执行一致。见 [`test_lite_marginal_pad_does_not_mask_conflicting_geometry`](GCWM/tests/test_grasp_geometry.py)。
- **2026-12-17 · Lite v125 精简校验**　原地张爪沿用执行条件，已撤离或无标点可预检。指尖扫掠碰撞仍拦截。见 [`test_lite_final_open_still_checks_finger_sweep`](GCWM/tests/test_lite_release_flow.py)。

- **2026-12-17 · v125 精简与修复**　部分张爪的退出条件与执行一致，缺少有效撤离依据时指向原位复核，保持现有碰撞保护。见 [`test_unverified_partial_opening_keeps_the_seat_available_for_recovery`](GCWM/tests/test_withdrawal.py)。

- **2026-12-17 · v125 修复**　预检与执行使用相同的夹距解析。切换字段名称后仍需同一动作才能复用检查。见 [`test_transport_aliases_reuse_exact_entry_across_spellings`](GCWM/tests/test_v125_gap_aliases.py)。

- **2026-12-16 · Lite v124 提示**　先给等价的自由空间动作排序，使用本接口时可在同轮执行首个满足目标且两项预检标志均通过的动作。仅 `feasible` 为真时继续检查下一候选。没有新增预检要求或自动派发。见 [`test_lite_conditional_moves_use_actual_feedback`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-16 · v123 Bug 修复**　与双臂执行共用起点直撤判定，向下、横移、原地保持或新开合继续拦截。倾斜指垫的上升证明在 2 mm 阈值两侧均适用。见 [`test_table_margin_keeps_stationary_descent_sideways_and_jaw_guards`](GCWM/tests/test_robodojo_motion.py)、[`test_table_margin_tilted_pad_can_lift_on_both_sides_of_threshold`](GCWM/tests/test_robodojo_motion.py)。

- **2026-12-16 · Lite**　普通原地松爪与执行使用相同判断，几何和碰撞检查不变。见 [`test_measured_approach_and_flat_release`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v122 迭代 14**　与执行端共用 Slide 备选生成。闭合命令包含过行程，判断是否仍在改变夹距时核对两指实测止点和既有指令。仅三段均通过时返回几何建议，不能用截断的零夹距代替实测止点。见 [`test_slide_setup_holds_a_confirmed_end_stop`](GCWM/tests/test_slide_motion.py)。
- **2026-12-16 · v122 迭代 13**　用当前实测旋转和请求旋转比较是否保持腕姿。显式保持姿态也可获得三段 Slide 建议，各段保留显式角度。转腕、改夹距或更换接触条件不可沿用建议。回报的手指距离明确为包络间隙。见 [`test_explicit_slide_setup_after_short_approach`](GCWM/tests/test_slide_motion.py)。

- **2026-12-16 · v122 迭代 12**　抓取几何和接触对象明确指向当前里程碑之外的物体时，单独按物体记录预检，提示切换目标或说明辅助操作。可按 target 查询。保留显式预检焦点，不从碰撞障碍猜目标。放行条件不变。见 [`test_off_goal_pickup_does_not_diagnose_the_previous_item`](GCWM/tests/test_pickup_scope.py)、[`test_candidate_split_and_explicit_setup_focus`](GCWM/tests/test_pickup_scope.py)。

- **2026-12-16 · v122 迭代 11**　部分松爪后若已有实测退距且未越过净空线，返回与实际张爪一致的退距和要求。候选预检不累计实测进度，未开始撤离时保留原地复核建议。见 [`test_preview_reports_the_same_measured_shortfall_as_opening`](GCWM/tests/test_withdrawal_feedback.py)、[`test_projected_progress_never_changes_live_backoff`](GCWM/tests/test_withdrawal_feedback.py)。

- **2026-12-16 · v122 迭代 5**　主模型预检空手、定姿、水平短推拉，若目标有明确边缘但起点未接触，每轮至多为一个请求补查两个几何候选。只在三段连续预检及实际投影落点检查通过后，才在当轮动态回包中建议短退、接近、试移。保持原请求被拒的结论。备选会标明高度差，不能用作视觉接触或跟随证据。见 [`test_checked_slide_setup_is_sequential_and_does_not_step`](GCWM/tests/test_slide_motion.py)。

- **2026-12-16 · v122 迭代 4**　首段精确闭爪复用实际执行的证据检查，预检不消耗授权。部分松爪后因夹距受阻时，提示核实支撑、完成释放，停留和正常撤离仍走原流程。见 [`test_current_close_preview_requires_same_evidence_as_motion`](GCWM/tests/test_iteration_previews.py)、[`test_partial_release_previews_ask_for_support_instead_of_another_grasp`](GCWM/tests/test_iteration_previews.py)。

- **2026-12-16 · v122 迭代 3**　抓取深度不合格时，仅在两侧共同存在可行区间时反馈沿手指方向的有符号位移区间，包含测量误差，区间向内取整。路径仍须另行复核。见 [`test_depth_feedback_reports_only_a_jointly_feasible_interval`](GCWM/tests/test_grasp_surface.py)。

- **2026-12-16 · v122**　和分段预检共用抓取入口提示及碰撞复核。仅在明确整件、受保护、给出接触和抓取几何时推荐搬运预检。见 [`test_pickup_hint_before_first_success_once_and_never_for_partial_box`](GCWM/tests/test_strategy_memory.py)。

**2026-12-15 · v120**　同一物体、同一起点的阻挡可跨几何版本提示。每次都按最新场景校验，历史诊断不授权执行。

**v120 Bug 修复**　同一轨迹同时计算登记位置和有依据的偏移位置。若替代边界先阻挡，返回 `collision.requires_remeasurement`，保留原障碍名称、接触部位和允许接触的起始进度。两种边界都安全的路线照常执行。见 [`test_edge_conflict_compares_identical_path_and_stops_before_stepping`](GCWM/tests/test_scene_memory.py)。

- **2026-12-15 · v118 Bug 修复**　普通移动进入已登记的插入通道时，几何可达仍需通过当前接触或动作类型检查。条件不足时保留 `geometry_feasible=True`，返回 `insert_ready=False` 和具体原因，不消耗证据。[`test_ordinary_advance_requires_current_contact_in_previews`](GCWM/tests/test_insertion_preview.py)、[`test_registered_pairs_require_insert_before_contact_retry`](GCWM/tests/test_insertion_preview.py)。

- **2026-12-14 · v118 Bug 修复** 原先调用方没有打印预检结果时，模型可能看不到有效的短退备选。现在本轮可另获 `withdrawal_recommendation`，原动作仍报告失败。改变几何、执行动作或撤销撤离依据后取消推荐。[`test_unprinted_preview_recommends_only_the_checked_exit`](GCWM/tests/test_exit_search.py)、[`test_exit_recommendation_expires_in_same_cell`](GCWM/tests/test_exit_search.py)。

- **2026-12-14 · v118 Bug 修复** 原先路径通过但缺释放依据时，执行才拒绝。现在几何通过且释放未获准时，返回 geometry_feasible=True、release_ready=False，feasible 和 predicted_reached 均为 False。只读检查不消耗授权。另对无法直退的已卸载手，若有已检查的较短替代动作，在返回值中单列 withdrawal_option。[`test_release_preview_rejects_missing_evidence_without_pausing`](GCWM/tests/test_release_preview.py)、[`test_flat_release_preview_keeps_valid_mark_and_other_hand_free`](GCWM/tests/test_release_preview.py)、[`test_short_exit_is_a_separate_checked_option`](GCWM/tests/test_exit_search.py)。

- **2026-12-14 · v118 Bug 修复** 短退后下一段曾被误判为新抓取。现从最近的实测端点判断是否继续原方向直退，允许显式保持腕姿，回插、侧移或明显转腕不能沿用撤离条件。[`test_staged_exit_matches_multileg_preview_and_never_authorizes_a_pick`](GCWM/tests/test_withdrawal.py)、[`test_exit_preview_checks_each_leg_without_consuming_the_exit`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v116** 与实际运动共用已卸载后的撤离判断，纯预检不消费退出许可。连续无解按 Python 回合统计。[`test_cancelled_pick_preserves_only_the_verified_exit`](GCWM/tests/test_withdrawal.py)。

- **v107** 与路线、技能预检共用每次 Python 调用的预算。下一批会超过 32 条、已用 45 秒或同一手同一部位对同一障碍累计 12 次碰撞预警时，交还控制权。已开始的批次完整返回。
- **v108** 空爪翻腕可行时仅提示备选，须显式规划后再执行。
- **v109** 分开返回 `feasible`、`predicted_reached`、`approximate` 及各臂 `position_error_mm`、`angle_error_deg`。关节向量按需读 `final_joints`。
- **v114 修复 · 2026-12-13** 新增与执行一致的定宽入位和收窄检查。预检不能替代当前视图的双指垫确认。
- **v114 授权修复 · 2026-12-13** 只读候选不改变当前闭爪授权。相同位置换腕姿时，候选失败与当前抓取冲突分开判断。[`test_rejected_alternative_keeps_verified_grasp`](GCWM/tests/test_robodojo_colour.py)。
- **v115 · 2026-12-13** 夹爪与登记障碍相交时，`collision.hand_section` 区分指根、指中段、指尖、掌部、腕部、支架和相机。沿指向近似直进并有有效接触几何时，`collision.entry` 从本段起点估计 `blocked_at_mm`、`min_advance_mm`、`max_pad_advance_mm`、`required_gap_mm`。第一处可能受阻的位置不授权运动。 [`test_no_axial_limit_for_incompatible_path`](GCWM/tests/test_entry_clearance.py)。 [`test_no_shorter_entry_when_already_colliding`](GCWM/tests/test_entry_clearance.py)。
- **回归约束** 翻腕建议不得改目标。路径可行但预计超差时不得推荐执行。[`test_preview_reports_half_turn_as_an_alternative_only`](GCWM/tests/test_robodojo_motion.py)、[`test_search_counts_but_never_recommends_predicted_misses`](GCWM/tests/test_preview_search.py)。 [`test_positive_setpoint_uses_requested_gap_even_after_visual_approval`](GCWM/tests/test_robodojo_colour.py)。

- **v119 · Slide** 接触许可只豁免碰撞。检查指尖能否接近未加余量的物体盒，缺少接触时提示先靠近边缘。[`test_slide_requires_an_edge_even_with_a_generous_obstacle_margin`](GCWM/tests/test_slide_motion.py)。

<a id="robo-preview_routes"></a>

### `robo.preview_routes`

`robo.preview_routes(candidates: list) -> dict`

- **2026-12-23 · Lite v127**　同批多段路线如果在相同的中间段已经失败，可复用该段的失败报告。每个候选独立返回，末段、布局变化、轨迹采样和滑动预检仍分别计算。见 [`test_rejected_intermediate_leg_reused_with_independent_reports`](GCWM/tests/test_failed_prefix.py)。

- **2026-12-23 · Lite v127**　侧视图对应具体路线和高度证据，建议被替换时不再自动发送，Python 修改返回值不影响原建议。见 [`test_clearance_profile_is_tied_to_its_route`](GCWM/tests/test_forecast_delivery.py)。

- **2026-12-22 · Lite v127**　分段预检与执行复用静止载荷接触判定，逐段核对指令，执行时不随微小偏移移动基准。见 [`test_anchor_is_fixed_across_live_rechecks_and_scoped_to_each_part`](GCWM/tests/test_stationary_contacts.py)。

- **2026-12-22 · Lite v127 Bug 修复**　对单段直运比较实际登记和测量推算的高度。若结果相反且先抬后移在两者均通过，附载荷下沿的侧视预检图。`route_option.segments` 可供重新规划，保留原 `selected_index` 与 `next_move`。见 [`test_height_risk_and_checked_detour_keep_original_route`](GCWM/tests/test_route_options.py)。

- **2026-12-21 · Lite v126**　只检查候选末段明确给出的接收抓取。多个候选的 `transfer_check.passing_indices` 单列接收端合格的索引，保留普通路线的选择结果。见 [`test_transfer_advice_never_overrules_ordinary_routes_or_solve`](GCWM/tests/test_relay_preview.py)。

- **2026-12-21 · v126**　逐段复用[空爪撤手判定](#robo-move_both)。保留已有推拉记录，原地张开后沿腕轴直退可通过静态碰撞检查，横向穿过物体仍按原规则预检。

- **2026-12-21 · v126**　多段推拉只在候选内更新预计包围盒，逐段检查扫掠。后续动作不依赖尚未取得的视觉证据。见 [`test_followup_sweep_uses_projected_endpoint_but_never_commits_it`](GCWM/tests/test_slide_motion.py)。
- **2026-12-20 · Lite v126 · 决策反馈**　同一端点的独立动作可在工具返回时附加 stationary_option。场景改变、预检额度耗尽或已运动时不继续试算。见 [`test_no_stale_preview_or_change_to_failed_plan`](GCWM/tests/test_lite_transport_options.py)。

- **2026-12-20 · Lite v126**　原先只报告各段执行目标数。整条路线可行时可选报最值得提速的一段，后段受阻不推荐前段加速。见 [`test_no_faster_segment_suggested_when_a_later_stage_fails`](GCWM/tests/test_motion_pace.py)。

- **2026-12-18 · Lite v125 Bug 修复**　按各条路线统计，保留原有选择顺序与结果字段。批量诊断提示在 routes[i] 查询原因和失败段，缺少到位预测的候选不记作通过。见 [`test_lite_loop_exposes_route_fields_even_when_only_printing_top_level`](GCWM/tests/test_lite_candidate_feedback.py)、[`test_path_summary_does_not_assume_arrival_without_prediction`](GCWM/tests/test_lite_candidate_feedback.py)。

- **2026-12-18 · Lite v125 Bug 修复**　逐候选投影已脱离后的连续直退，允许空手原位继续张开再直退。预检不消耗实测撤离参照，假设的分离不能提前授权新抓取或跳过带载松爪的观察要求。见 [`test_lite_exit_chain_survives_stationary_widening`](GCWM/tests/test_lite_exit_continuation.py)。

- **2026-12-18 · Lite v125 Bug 修复**　路线首段与单段预检统一识别原位张爪。后续从别处回到起点时不能借用当前端点的释放判断。见 [`test_lite_future_return_to_start_is_not_stationary_open`](GCWM/tests/test_lite_stationary_open.py)。

- **2026-12-17 · v125**　受阻路线与单次预检复用结构化抓取约束。沿程位置与指垫需求都从段首计算，原候选排序和预检结论保留。见 [`test_preview_sweep_retains_segment_origin_and_obstruction_in_both_interfaces`](GCWM/tests/test_grasp_constraints.py)。

- **2026-12-17 · Lite v125 Bug 修复**　轻微触边的路线可参与选择，提示随对应路线和段号返回，不传给其他候选。见 [`test_lite_marginal_grasp_reaches_and_closes_with_advice`](GCWM/tests/test_lite_motion.py)。
- **2026-12-17 · Lite v125 精简校验**　部分张开后的短撤离和最终张爪按相同规则预检，双持目标转角达 45° 也会继续计算真实路径。见 [`test_lite_can_finish_opening_without_another_picture`](GCWM/tests/test_lite_release_flow.py)、[`test_dual_turn_threshold_is_only_a_standard_policy_rule`](GCWM/tests/test_lite_loaded_turn.py)。

- **2026-12-17 · v125 精简与修复**　复核有效且退距可测时保留撤离方案。试松不足仍要先原位完成释放或恢复抓持。见 [`test_partial_release_review_then_withdrawal`](GCWM/tests/test_withdrawal.py)、[`test_unverified_partial_opening_keeps_the_seat_available_for_recovery`](GCWM/tests/test_withdrawal.py)。

- **2026-12-17 · v125 修复**　入位开度在整批候选、历史复用和 `next_move` 中均可直接重放。见 [`test_entry_alias_routes_replay_exact_public_next_move`](GCWM/tests/test_v125_gap_aliases.py)、[`test_entry_alias_survives_preview_budget_replay`](GCWM/tests/test_v125_gap_aliases.py)。

- **2026-12-16 · Lite v124 提示**　补充 `selected_index` 和 `next_move` 的含义。批量检查后返回首条通过路线的下标和第一段，全部失败时两者均为 `None`。后续段仍取决于实际运动结果。见 [`test_lite_chains_only_interchangeable_free_space_moves`](GCWM/tests/test_lite_prompt.py)、[`test_preview_selects_first_complete_route_in_one_cell`](GCWM/tests/test_withdrawal.py)。

- **2026-12-16 · Lite**　多段预检沿用普通原地释放的判断，支持变化或交接仍按对应条件复核。见 [`test_measured_approach_and_flat_release`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v122 迭代 12**　抓取几何和接触对象明确指向当前里程碑之外的物体时，单独按物体记录预检，提示切换目标或说明辅助操作。可按 target 查询。保留显式预检焦点，不从碰撞障碍猜目标。放行条件不变。见 [`test_off_goal_pickup_does_not_diagnose_the_previous_item`](GCWM/tests/test_pickup_scope.py)、[`test_candidate_split_and_explicit_setup_focus`](GCWM/tests/test_pickup_scope.py)。

- **2026-12-16 · v122 迭代 11**　部分松爪后若已有实测退距且未越过净空线，返回与实际张爪一致的退距和要求。候选预检不累计实测进度，未开始撤离时保留原地复核建议。见 [`test_preview_reports_the_same_measured_shortfall_as_opening`](GCWM/tests/test_withdrawal_feedback.py)、[`test_projected_progress_never_changes_live_backoff`](GCWM/tests/test_withdrawal_feedback.py)。

- **2026-12-16 · v122 迭代 5**　保留原生 `slide` 失效信息和预测推移段索引 `slide_segments`。内部建议沿用同一预检链和候选限额。旧几何失效时撤销建议，不代替模型提交的候选或覆盖 `next_move`。见 [`test_checked_slide_setup_is_sequential_and_does_not_step`](GCWM/tests/test_slide_motion.py)。

- **2026-12-16 · v122 迭代 4**　推拉的贴边接近同时检查手指沿途是否深入原盒后继续长距离横移。非零接触起点不再跳过这一检查，保留长距离空行程后贴边、试移和正常升降。预检和执行共用。见 [`test_delayed_contact_must_not_traverse_an_obstacle`](GCWM/tests/test_slide_motion.py)、[`test_slide_requires_an_edge_even_with_a_generous_obstacle_margin`](GCWM/tests/test_slide_motion.py)、[`test_current_close_preview_requires_same_evidence_as_motion`](GCWM/tests/test_iteration_previews.py)。

- **2026-12-16 · v122 迭代 2**　日志使用末端接触、释放、插入检查后的结果。保留候选顺序，纯本地拒绝不借用上次后端调用编号。见 [`test_release_refusal_overrides_passed_geometry_before_journaling`](GCWM/tests/test_iteration_previews.py)、[`test_insert_candidate_order_and_following_dispatch`](GCWM/tests/test_iteration_previews.py)、[`test_local_skill_refusals_do_not_borrow_previous_host_call`](GCWM/tests/test_iteration_previews.py)。

- **2026-12-16 · v122 迭代 1**　原来只在最后一段识别抓取。含中间抓取和后续同手移动的普通路径也应指出空载假设，并按入位段提示切分 `approach` 和 `carry`。仍不自动假设闭爪或修改碰撞配置。见 [`test_pickup_midroute_does_not_count_as_a_loaded_preview`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v122**　首次出现整件抓取候选时就可以提示检查另一手让位和带载可达性。不强制增加预检，局部保护盒不视为整件。见 [`test_rebinding_and_partial_box_do_not_recycle_stale_evidence`](GCWM/tests/test_strategy_memory.py)。

**2026-12-15 · v120**　同一物理状态下归并反复受阻的候选。编辑保护盒后不可复用旧可行路线。

**v120 Bug 修复**　新增或撤销边界对照时，清除旧路线及预接近复用记录。单段、批量和执行共用边界检查，正常贴边试移保留原接触例外。见 [`test_slide_observation_syncs_the_live_box_without_a_second_guard`](GCWM/tests/test_scene_memory.py)。

- **2026-12-15 · v118 Bug 修复**　后续段沿用前一段预计关节姿态，进入插入通道需在新端点复核。拒绝的候选不生成 `next_move`，平行于通道但在开口外的路线不受影响。[`test_later_stroke_checks_projected_endpoint_without_spending_current_evidence`](GCWM/tests/test_insertion_preview.py)。

- **2026-12-14 · v118 Bug 修复** 仅在没有已通过的用户路线或技能时推荐另行预检通过的短退。保留原 `next_move`、`selected_index` 和搜索额度。后来找到可行方案时不再推荐旧备选。[`test_explicit_success_supersedes_short_exit_in_same_cell`](GCWM/tests/test_exit_search.py)、[`test_search_stop_never_relabels_an_exit_as_a_submitted_route`](GCWM/tests/test_exit_search.py)。

- **2026-12-14 · v118 Bug 修复** 受保护的松爪逐手、逐段检查，不把当前证据当作移动后的授权。所有提交路线均失败时，对符合条件的首段撤离可在对应失败行返回 withdrawal_option。最多增加一次轴向和四次小幅偏移检查，计入同一预算。原 routes 顺序、selected_index 与 next_move 不变，已有可用候选时不另搜。[`test_preview_projects_valid_exit_without_granting_live_release`](GCWM/tests/test_release_preview.py)、[`test_exit_search_shares_limits_and_reports_in_python`](GCWM/tests/test_exit_search.py)、[`test_exit_search_preserves_successful_choices_and_later_failures`](GCWM/tests/test_exit_search.py)。

- **2026-12-14 · v118 Bug 修复** 撤离检查从首段扩展到每条候选的连续撤离段，独立推演两手的位置与姿态。保持不动的手可稍后开始。预计已退清或中途改向后，后续入位恢复抓取检查。预检不改变实际授权。[`test_exit_preview_checks_each_leg_without_consuming_the_exit`](GCWM/tests/test_withdrawal.py)、[`test_exit_tracks_only_the_moving_hand_and_ends_on_home`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v116** 原有 `routes` 保留。新增 `selected_index` 和 `next_move`，按输入顺序选首条各段均可行且预期到位的路线，仅复制首段的公开参数。无通过路线或缺精度标志时两项均为 `None`。仅适用于当前场景下满足相同任务约束的候选。[`test_preview_selects_first_complete_route_in_one_cell`](GCWM/tests/test_withdrawal.py)。

- **v106** 一次最多四条候选，每条一至四段。各候选从同一真实观测独立起算，段间传递预测关节和开度。接触或支撑改变后按实测重算。
- **v107、v109** 共用预检预算。支持分段列表和 `{name, segments}` 两种写法，汇总各臂最大误差，首个不可行或预计超差的段以从零开始的 `failed_segment` 标出。
- **v113** 规划提示要求按优先级批量比较，找到满足到位和接触条件的方案后停止枚举。
- **v114 修复 · 2026-12-13** 按臂投影夹距和是否已移动。通过的两段路线仅为完全匹配的预接近指令提供抓取参照。已移动、已取消或已更新场景时重新预检。第一段不授权闭爪。
- **v114 授权修复 · 2026-12-13** 只读路线的候选几何失败保留当前证据。预检通过不能单独恢复已撤销的闭爪许可。[`test_rejected_alternative_keeps_verified_grasp`](GCWM/tests/test_robodojo_colour.py)。
- **v115 · 2026-12-13** 双臂预检和分段路线共用同一诊断。若指段受阻且存在相对边界，最多增加一次侧向对中的本段预检。只在维持原夹距、接触点和其他约束后通过的情况下返回 `collision.entry.centered_xyz`（世界米）。原候选仍为失败，须重验修改后的完整路线。 [`test_centering_suggestion_passes_recheck_without_changing_contacts`](GCWM/tests/test_entry_clearance.py)。 [`test_no_centering_suggestion_when_other_checks_fail`](GCWM/tests/test_entry_clearance.py)。
- **回归约束** 一个候选提前失败不影响其他候选，张爪扫掠须从上一段预测开度继续。[`test_route_stops_at_first_precision_miss_and_checks_other_candidates`](GCWM/tests/test_scene_motion.py)、[`test_route_preview_chains_pose_and_jaw_sweep_from_one_observation`](GCWM/tests/test_scene_motion.py)。 [`test_unusable_or_stale_route_cannot_authorize_preshape`](GCWM/tests/test_robodojo_colour.py)、[`test_small_grasp_and_checked_free_waypoint_work_without_relaxing_final_entry`](GCWM/tests/test_robodojo_colour.py)。

- **v119 · Slide** 候选内的试移不会凭预测到位获得续推许可，其他候选和实际状态不变。[`test_slide_continuation_keeps_predictions_local`](GCWM/tests/test_slide_motion.py)。

<a id="robo-preview_layouts"></a>

### `robo.preview_layouts`

`robo.preview_layouts(support: str | list[str], route: list, shifts_xy=None, *, last_n: int = 1, arm: str | None = None, pickup: dict | None = None) -> dict`

- **2026-12-22 · v126**　支持同时平移多个已登记部件，按各自实体检查扫掠，保留中空区域。试算隔离于现场。Lite 中有意接触的非平移运动继续检查碰撞，不因腕姿或高度变化判作无效 Slide。见 [`test_group_layout_preserves_empty_space_and_live_geometry`](GCWM/tests/test_preview_layouts.py)、[`test_lite_nonplanar_contact_is_not_a_required_slide`](GCWM/tests/test_slide_motion.py)。

- **2026-12-21 · v126**　同一手贴边续推时，布局预检沿用动作预检的起始位置。上段无跟踪且登记中心未变时，按手部位移估算起点，在布局 0 标为 `center_source=projected_from_hand`。普通布局仍使用登记中心。见 [`test_followup_sweep_uses_projected_endpoint_but_never_commits_it`](GCWM/tests/test_slide_motion.py)、[`test_slide_sweep_agrees_in_layout_preview_and_dispatch`](GCWM/tests/test_slide_motion.py)。
- **2026-12-18 · Lite v125 提示**　末段双手都有位置目标时，明确指定随底座移动的手，支持只平移其中一侧。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-17 · v125 修复**　`passing_indices` 保留原位下标 0。新增 `baseline_feasible`、`passing_shift_indices` 和 `any_shift_feasible`，位移沿用原下标，从 1 开始。另支持 `pickup.held_span_mm`。见 [`test_only_baseline_passes_without_a_feasible_shift`](GCWM/tests/test_v125_outcome_fields.py)、[`test_shift_indices_keep_original_positions_and_require_both_checks`](GCWM/tests/test_v125_outcome_fields.py)。

**2026-12-16 · v122 · 迭代 10**　布局试算保留抓取物原始世界盒的八个角点，避免斜腕将薄件估计过厚。[`test_pickup_box_tracks_orientation_offset_and_padding`](GCWM/tests/test_layout_pickup.py)。

- **2026-12-16 · v121 Bug 修复**　显式传入 `shifts_xy=[]` 或 `()` 时仅预检原位，保留携物碰撞检查。原位通过不能用作平移许可。省略参数或传 `None` 仍比较原位与三个默认位移，重复、零位移和无效输入仍拒绝。见 [`test_empty_shifts_only_check_stationary_layout`](GCWM/tests/test_preview_layouts.py)、[`test_exit_collision_with_payload_is_checked_before_transport`](GCWM/tests/test_layout_pickup.py)。
- **v114** 比较已登记底座的原位与最多三个平移候选，默认尝试靠近和居中。仅平移选定手最后 `last_n` 段的目标与抓取点。路线须可行且预计到位，移动候选还要通过桌边和障碍扫掠检查。
- **v114** `pickup` 让零件在底座平移时保持静止，随后仅在场景副本里转为随手载荷。只检查提起后的出口姿态及后续搬运。底座搬移、抓取接近、到达出口的路径须另验，`head.px_per_cm` 只估计图像尺度。
- **回归约束** 不改现场或产生可直接执行的搬移记录，不把同一零件重复算作静物和载荷。[`test_layout_is_read_only_and_matches_current_route`](GCWM/tests/test_preview_layouts.py)、[`test_source_is_a_sweep_blocker_but_never_a_second_static_part`](GCWM/tests/test_layout_pickup.py)。

- **v119 · Slide** 单段贴边推拉的 `sweep` 计入对侧机械臂和载荷。只有原位通过时，明确说明平移不可行。普通布局比较保留原语义。[`test_slide_only_allows_contact_with_the_chosen_object`](GCWM/tests/test_slide_motion.py)。

- **v119 追加修复**（v126 已调整）　贴边布局还会检查工作臂自身。移动物体扫掠和继续移动的测量依据分别判断，应选择通过的非零位移索引。[`test_slide_cannot_cross_own_base_even_with_clear_endpoints`](GCWM/tests/test_slide_geometry.py)、[`test_slide_continuation_keeps_predictions_local`](GCWM/tests/test_slide_motion.py)。

<a id="robo-preview_focus"></a>

### `robo.preview_focus`

`robo.preview_focus(target: str, purpose: str) -> None`

- **v107–v108** 在当前里程碑中按手记录预检，同一段 Python 用 `target` 和自定义 `purpose` 细分物体与操作目的，避免串用不同目标的预测。
- **回归约束** 不同目标、变更后的里程碑和反向接近分别记忆。[`test_distinct_scopes_revisions_and_reverse_approach_remain_independent`](GCWM/tests/test_preview_history.py)。

<a id="robo-preview_history"></a>

### `robo.preview_history`

`robo.preview_history(target: str | None = None, purpose: str | None = None) -> list[dict]`

- **2026-12-18 · Lite v125 提示**　区分无参读取当前范围和传入 target 跨里程碑检索，避免查错范围。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-16 · v122 迭代 12**　抓取几何和接触对象明确指向当前里程碑之外的物体时，单独按物体记录预检，提示切换目标或说明辅助操作。可按 target 查询。保留显式预检焦点，不从碰撞障碍猜目标。放行条件不变。见 [`test_off_goal_pickup_does_not_diagnose_the_previous_item`](GCWM/tests/test_pickup_scope.py)、[`test_candidate_split_and_explicit_setup_focus`](GCWM/tests/test_pickup_scope.py)。

- **2026-12-16 · v122 迭代 7**　原保护范围复核确实拦截时，碰撞详情提供 `prior_span_mm`。同轮汇总的 `last_prior_span_mm` 对应最近一次被命中的旧盒世界轴尺寸，仅用于核对争议。见 [`test_reduction_after_a_block_rechecks_the_old_extent_on_the_actual_path`](GCWM/tests/test_proxy_guard.py)、[`test_prior_bounds_diagnosis_survives_other_blocks_in_the_same_cell_only`](GCWM/tests/test_preview_history.py)。

- **2026-12-16 · v122 迭代 6**　保留最近一轮同一组内被旧轮廓拦截的次数、最近命中的物体名和复测建议。仅用结构化 `reduced_bounds` 判断。当前保护盒碰撞、其他测量争议和实际发生的碰撞分别处理。入位深度诊断照常保留。见 [`test_prior_bounds_diagnosis_survives_other_blocks_in_the_same_cell_only`](GCWM/tests/test_preview_history.py)、[`test_entry_detail_remains_visible_alongside_prior_bounds`](GCWM/tests/test_preview_history.py)。

- **v107–v108** 跨轮查询本局预测通过的端点、受阻段及障碍。主控和审核均可读取。运动或场景更新后旧结果仅供参考，预测不能作为实际接触或验收证据。
- **v109** 记录止于首个预计超差段，不推断后续段。
- **v115 · 2026-12-13** 对带有入位诊断的失败记录，`last_reason` 最多保留 360 个字符，供下一轮查看受阻深度、所需行程及经预检的横向修正。普通原因仍上限 180。
- **2026-12-15 · v121**　同一物体的别名和部件共享受阻记录，按 `purpose` 区分操作目的，不跨物体借用。见 [`test_aliases_share_blocked_routes_and_preserve_purpose`](GCWM/tests/test_scene_graph.py)。
- **回归约束** 起点或场景变化后不沿用旧可行路线。[`test_start_or_scene_change_invalidates_cached_feasible_route`](GCWM/tests/test_preview_search.py)、[`test_predicted_miss_ends_history_at_the_failed_segment`](GCWM/tests/test_preview_history.py)。

<a id="robo-preview_home"></a>

### `robo.preview_home`

`robo.preview_home(arm: str = 'both', *, avoid=None) -> dict`

- **2026-12-16 · v123 Bug 修复**　与归位执行共用实测低位直撤判定，障碍仍能阻止归位。见 [`test_table_margin_home_can_lift_but_not_through_obstacle`](GCWM/tests/test_robodojo_motion.py)。

- **v114 兼容入口** 等价于 `robo.home(..., preview=True)`，复用回零碰撞检查。
- **回归约束** 不下发动作，受保护盒应改变预检结果。[`test_home_preview_and_execution_protect_a_box_on_the_swing`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-home"></a>

### `robo.home`

`robo.home(arm: str = 'both', *, avoid=None, preview: bool = False) -> Home | dict`

- **2026-12-18 · Lite v125 提示**　补充避障盒按世界坐标最小角与最大角成对传入的示例，预检和执行共用。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-16 · v123 Bug 修复**　指尖单独触及 2 mm 余量时可先安全抬升。已含余量的手部包络触桌、从桌外扫入桌边或扫过障碍等情况仍禁止运动。见 [`test_table_margin_home_can_lift_but_not_through_obstacle`](GCWM/tests/test_robodojo_motion.py)、[`test_table_margin_lift_cannot_clip_the_side_of_the_table`](GCWM/tests/test_robodojo_motion.py)。

**2026-12-15 · v120**　有载荷时监测夹持。实际归位后让对应手的旧位置证据失效。

- **2026-12-14 · v118 Bug 修复** 归位动作没有 xyz，以前可能留存工作手的旧撤离参照。实际归位终止对应手的撤离，预检或另一手单独归位不会消耗该参照。[`test_exit_tracks_only_the_moving_hand_and_ends_on_home`](GCWM/tests/test_withdrawal.py)。

- **v104** 回初始关节时保留夹爪指令，低位手可先抬升再摆回。预检与执行检查桌面、双臂、登记障碍、负载及临时 `avoid` 盒。
- **v107** `home(preview=True)` 共用预检预算，返回预计步数和采样轨迹。兼容入口 `preview_home` 转调同一预检。
- **回归约束** 终点可达也须检查摆动途中碰撞，回零遇到本局步数上限应报告中断。[`test_home_preview_and_execution_protect_a_box_on_the_swing`](GCWM/tests/test_robodojo_colour.py)、[`test_home_stops_at_episode_limit_and_reports_interruption`](GCWM/tests/test_robodojo_motion.py)。

## 接触测量与插入

<a id="robo-contact_view"></a>

### `robo.contact_view`

`robo.contact_view(arm, tip_xyz, surface_xyz, *, also_frame=(), reference='cam_head', direction=None, tolerance=None, axial_tolerance=None, pixel_error_px=2.0) -> dict`

- **2026-12-16 · v122 迭代 16**　精度预检曾隐式依赖被载荷遮住的工作腕。若某个入口的整个标点误差窗都需穿过该腕未加余量的载荷盒，返回 `occlusion_risk`，去掉该隐式相机重算。有真实可见证据时仍可显式指定该腕。盒内点、擦边、仅取景的末点不触发。见 [`test_load_screen_requires_full_crossing`](GCWM/tests/test_observer_precision.py)、[`test_optional_wrist_behind_load_does_not_supply_precision`](GCWM/tests/test_observer_precision.py)。

- **2026-12-15 · v118 Bug 修复**　`also_frame` 可传展开的点列表或成对的 `[(tip, surface)]`，两者按相同顺序参与精度与取景检查。保留末尾独立点，拒绝缺维、非有限值和错位配对。[`test_observer_accepts_both_landmark_forms`](GCWM/tests/test_insertion_preview.py)。

- **v102、v106** 由空闲腕选取同时看见操作点和目标的视角，`also_frame` 可要求更多接触点入画。持物腕不可充当观察腕。
- **v110** 按实际预检终点重新计算每一对的可分辨性与误差，分别报告路径可达和测量精度。
- **v111、v112** 仅实测失败才记住不良视角。同一抓持重复登记不清除记录，排除原地动作，用完可达新视角后停止。
- **v115 · 2026-12-13** 候选腕姿初筛与完整路径使用相同的夹爪开度约定。未知来源保留原有外包络，最终仍检查完整路径。
- **v115 · 取景精度** 曾有调用只判断路径可达就执行未满足测量精度的动作。指定容差时若 `feasible=True` 但 `precision_ok=False`，保留误差、原因与路径诊断，不返回 `move_both`，也不登记为取景尝试。精度达标或未指定容差的可行观察动作仍可执行。
- **v115 · 2026-12-14** 此前只要缺证据就可能建议移腕。现在主提示和复核提示仅在精细操作看不清关键细节时建议用空载、未分配任务的手补视角。普通平放优先复用已有图，无可行观察位时保留工作手姿态。是否已分配任务由模型判断，接口仍按原规则检查载荷和路径。[`test_the_contract_includes_planning_motion_and_image_context_rules`](GCWM/tests/test_play.py)、[`test_review_guidance_preserves_contact_and_checks_the_requested_gripper`](GCWM/tests/test_review_owner.py)。
- **回归约束** 路径可达不代表精度足够，复测不能循环。[`test_unreachable_precision_is_not_an_unreachable_route`](GCWM/tests/test_observer_precision.py)、[`test_uncertain_insert_reobserves_from_new_bearings_then_stops`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-approach_gap"></a>

### `robo.approach_gap`

`robo.approach_gap(views, direction, *, step: int, pixel_error_px: float = 2.0, previous=None, tolerance=None, axial_tolerance=None, refine=False) -> dict`

- **2026-12-18 · Lite v125 Bug 修复**　相同帧、相机与原始像素再次参与测量时，`same_pixels_as` 指向首次观测的 `evidence_id`。各次保留自己的误差和计算结果，避免把更改误差假设当成新证据。见 [`test_gap_new_error_bound_is_not_a_new_observation`](GCWM/tests/test_insert_options.py)。

- **2026-12-18 · Lite v125**　实测结果可在同一端点直接传给尖端登记与插入。复核原始像素时保留输入误差下限，`measurement_id` 仍用于验收。见 [`test_selected_marks_reach_tip_and_insert_like_raw_pixels`](GCWM/tests/test_visual_batch.py)。

- **2026-12-17 · Lite v125**　`measurement_id` 可传给 `verify.check`。验收使用原账本的副本。低于 2 px 的自选误差仅在原始双视角标点完整、仍可分辨时按 2 px 保守扩大，不修改原测量或运动控制。见 [`test_conservative_pixel_bound_covers_direct_recalculation_on_the_same_points`](GCWM/tests/test_lite_numeric_checks.py)。

- **2026-12-16 · v125**　Lite 的独立间距测量按调用时的里程碑和动作端点绑定。忽略插入内部测量与纯投影。使用宿主留存的结果及误差。见 [`test_lite_measurement_reuses_only_the_host_result`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · v122**　只靠公开投影回填的间距改为 `predicted`，保留几何值，不能用来缩小误差、纠偏或验收。仍可使用两路独立实测或成功的 RGB 细化。见 [`test_projection_cannot_shrink_uncertainty_on_copy_or_retry`](GCWM/tests/test_projection_provenance.py)、[`test_projected_seeds_need_rgb_refinement`](GCWM/tests/test_projection_provenance.py)。

- **2026-12-14 · v117 Bug 修复** 以前部分失败路径没有重投影误差，漏记了标点。现在记录所有合法输入标点，并保留实际求解视角。冲突判断使用记录副本，原始几何结果不改写。[`test_new_view_disagreement_revokes_both_approval_and_correction`](GCWM/tests/test_measurement_reuse.py)、[`test_reconcile_uses_unabridged_endpoint_before_display_limit`](GCWM/tests/test_measurement_reuse.py)。

- **2026-12-14 · v117** 过去只传带 `travel` 的测量。现在审核可复用同端点最近三组不同的显式测量，包含相机、对应点、误差和失败状态。动作后失效，审核读取独立副本。仅当前方间距超过误差、精度足够且有横向偏移时向纠错模型提供世界坐标修正向量。[`test_gap_reuse_preserves_marks_and_metric_bounds_without_sharing_mutable_results`](GCWM/tests/test_measurement_reuse.py)、[`test_measurement_ends_at_motion_including_release`](GCWM/tests/test_measurement_reuse.py)、[`test_review_only_exposes_a_precise_offset_for_free_space_realignment`](GCWM/tests/test_measurement_reuse.py)。

- **v101、v106** 用同一动作端点的至少两张原始 RGB 图测有符号轴向距离、横向偏差与误差。`previous` 比较同方向、同特征前后的指垫与负载位移，差值区间跨零时无法据此确认滑移。
- **v110** 横向偏差上界在容差内才判对齐，下界超差才建议纠偏，其余先复测。默认保留 2 px，`refine=True` 仅用于清晰对应角点，至少两路可靠且所有标记视角一致才采纳。
- **v111** 细化未提升空间精度时保留原始测量，观测矛盾时要求复测。
- **回归约束** 临界值不能触发盲目调姿，低对比度不能丢掉精度更好的原测量。[`test_lateral_bounds_control_correction`](GCWM/tests/test_insertion_precision.py)、[`test_refinement_preserves_more_precise_wrist_baseline`](GCWM/tests/test_measurement_selection.py)。

<a id="robo-held_tip"></a>

### `robo.held_tip`

`robo.held_tip(arm, views=None, *, step=None, clear=False, required_pairs=None, feature=None) -> dict`

- **2026-12-19 · Lite v126 Bug 修复**　同一单元中重新标注、清除或切换尖端时撤销该手待返回的对齐候选，即使新标注失败也不沿用。仅读取原尖端时保留。见 [`test_fit_tip_reference_change_disarms_only_the_pending_advice`](GCWM/tests/test_rigid_fit.py)。

- **2026-12-18 · Lite v125 Bug 修复**　单点配合可用 `feature` 区分同一静止抓持下的不同实测点。切换点或清理未执行的同帧草案会撤销接触证据，保留运动保护。图谱按抓持周期记录点名、局部位置、误差和当前选择。运动、抓持变化或滑移疑点会阻止沿用旧选择。见 [`test_lite_named_tip_reselects_measurement_not_contact`](GCWM/tests/test_insert_options.py)、[`test_lite_feature_cache_independent_of_physical_grasp_guards`](GCWM/tests/test_insert_options.py)。

- **2026-12-18 · Lite v125**　`views` 可传当前实测行，使用各相机首点。原始裸坐标仍需明确步号，不给旧图补当前时间。见 [`test_selected_marks_cannot_stamp_raw_or_old_pixels`](GCWM/tests/test_visual_batch.py)。

- **2026-12-18 · Lite v125 Bug 修复**　过去漏传步号、步号过期和视角不足都会提示重标。现在区分原因并指出当前观察步号。仅当标记来自当前端点时可原点补传步号，旧帧仍须重新观察。见 [`test_held_tip_missing_step_can_retry_same_marks`](GCWM/tests/test_held_tip_feedback.py)。

- **2026-12-17 · Lite v125 Bug 修复**　已全开或完成有效撤离且无新载荷时，重复 `clear=True` 不再把空爪记作滑移。重新抓持后清除尖端仍使旧测量失效。见 [`test_lite_cleanup_does_not_reuse_an_opening_after_a_new_grasp`](GCWM/tests/test_lite_release_flow.py)。
- **2026-12-17 · Lite v125 精简校验**　试松后已清除的尖端可重复清理，先后清除尖端与载荷均保留有效撤离起点。试松量不足以证明脱离时仍可原地张爪，但不授予撤离许可。见 [`test_lite_can_finish_opening_without_another_picture`](GCWM/tests/test_lite_release_flow.py)、[`test_lite_small_trial_cleanup_does_not_force_a_tip_remeasurement`](GCWM/tests/test_lite_release_flow.py)。

- **2026-12-16 · v122**　过滤公开投影像素。剩余不足两路真实观察时不登记尖端，保留查询和已可信尖端用于后续操作的能力。见 [`test_projected_insert_cannot_verify_alignment`](GCWM/tests/test_projection_provenance.py)。

- **2026-12-15 · v121**　部分张爪后尖端可能已自动清除。确认脱离并清除载荷后、尚未开始撤离时，对已清空的尖端再次调用 `clear=True` 不再抹去有效的撤离起点。仍须实际直退并核对净空，才能继续原位张开。仍有载荷、撤离过短、证据有争议或重新承托时继续拒绝。见 [`test_redundant_tip_cleanup_needs_a_measured_exit`](GCWM/tests/test_release_cleanup.py)、[`test_tip_cleanup_never_confers_withdrawal_authority`](GCWM/tests/test_release_cleanup.py)。

- **v102、v108** 从多视角登记相对工具中心的尖端偏移，随腕姿推算尖端位置。多点配合登记 `required_pairs`，滑移后重测。
- **v112** 同一抓持的重复登记保留失败视角、配对参照和推进进度，不延长过期的接触授权。
- **v113** 用初始和最近可信测量检查累积漂移。矛盾时保留参照、暂停推进和松爪，复测确认滑移后重建。微调方向、增加配合点不能覆盖原有参照。
- **回归约束** 同帧或跨帧反复小改标不能绕过滑移判断。[`test_reobserving_the_same_grasp_cannot_accumulate_small_edits`](GCWM/tests/test_robodojo_colour.py)、[`test_unresolved_tip_retains_reference_but_blocks_direct_strokes`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-insert"></a>

### `robo.insert`

`robo.insert(target, direction, depth: float | None = None, *, total_depth_m: float | None = None, arm: str = 'right', tip_offset=None, plane_point=None, camera: str = 'cam_head', min_score: float = 0.2, speed: float = 0.25, tolerance: float = 0.003, preview: bool = False, use_held_tip=False, views=None, paired_views=None, step=None, pixel_error_px=2.0, contact: dict | None = None, refine: bool = False) -> dict`

- **2026-12-22 · Lite v127**　插入与单臂移动共用静止侧支撑判断。远端跟随异常时可附手部行程、投影位移及仅沿轴移动假设下的滞后估计，供决策参考。见 [`test_single_arm_moves_and_insertion_share_the_same_support_check`](GCWM/tests/test_stationary_contacts.py)。

- **2026-12-22 · Lite v126**　已有可执行目标时允许直接推进。视觉无法确定修正量时保留原请求，沿途仍检查运动学与碰撞。插入工作手只用实测夹距监测掉件，避免将入口遮挡当作滑移。触发时立即停止推进，不登记入座。见 [`test_lite_uncertain_alignment_uses_requested_axis_and_checks_sweep`](GCWM/tests/test_lite_motion.py)、[`test_lite_measured_insert_reports_drop_without_certifying_seat`](GCWM/tests/test_lite_motion.py)。

- **2026-12-21 · Lite v126**　实际运动后，当前抓持的载荷投影和可见端跟踪均可靠且明显滞后时，返回 `insert_observation`。预计和实测位移均为图像像素。保留 `reached`、原始支撑记录与释放条件，无可靠证据时不下结论。见 [`test_lag_keeps_reached_and_existing_seat_permissions`](GCWM/tests/test_insert_flow.py)、[`test_insert_lag_distinct_from_actuator_result`](GCWM/tests/test_lite_object_feedback.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　Lite 回包 `motion` 中深度和横向偏移分别标成 `estimated_depth_m` 和 `lateral_error_m`。到位但入座未确认时提示检查实际支撑，保留原 Python 返回键。见 [`test_reached_is_independent_of_object_outcome`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-19 · Lite v126 Bug 修复**　单点预检即使在调用者指定的容差内，也可根据明确点对、横偏相对测量误差、轴向间隙和预检改善量给出可选的 `fit_candidate.next_move`。已有通过或拒绝结论、接触许可与执行阈值均保持不变。见 [`test_optional_centering_preserves_original_verdict`](GCWM/tests/test_optional_centering.py)、[`test_optional_centering_from_independent_marks`](GCWM/tests/test_optional_centering.py)、[`test_optional_centering_suppresses_no_improvement`](GCWM/tests/test_optional_centering.py)。

- **2026-12-19 · Lite v126 Bug 修复**　单手持物时，单次直接插入预检在入口外发现横向超差，工具回包附 `fit_candidate`。保留估计的轴向间隙，仅在净空充足且路径、夹持点终点均通过预检时附 `next_move`，其他情况保留试算方式。模型可自行选择是否将参数交给 `move_both`。不改变原预检失败结论、接触许可或执行条件。见 [`test_fit_draft_on_external_miss_is_optional_and_tangential`](GCWM/tests/test_rigid_fit.py)、[`test_fit_draft_ignores_progress_and_unrelated_failures`](GCWM/tests/test_rigid_fit.py)、[`test_fit_advice_never_dispatches_or_promotes_an_unchecked_move`](GCWM/tests/test_rigid_fit.py)。
- **实测对齐**　`insert(preview=True)` 的单点对齐复用原预检。明确的多点配合先验证身份和间隙，再对所有配合点校验同一个刚体动作。预检返回的 `next_move` 只对当时位姿和场景有效，`geometry_only` 不证明入座。见 [`test_fit_measured_alignment_reuses_insert_preview`](GCWM/tests/test_rigid_fit.py)、[`test_fit_paired_offset_checks_every_registered_point`](GCWM/tests/test_rigid_fit.py)。

- **2026-12-18 · Lite v125 Bug 修复**　重复预检只复用同一端点、机械臂、起始关节与目标位姿的直线逆解，命中返回 `kinematics_reused=True`。始终重算路径碰撞并检查当前接触证据。单点配合为相同像素换名时提示重复。见 [`test_repeated_insert_solve_rechecks_contact_and_collision`](GCWM/tests/test_insert_options.py)。

- **2026-12-18 · Lite v125 Bug 修复**　单点直接插入将候选入口与实际配合状态分开。只改总深度时，对同一入口、方向、参考点、容差重算标点与整段路径。工作手已离座、入口变化或抓持异常时仍要求有效观测。见 [`test_depth_only_rechecks_same_entry_without_new_marks`](GCWM/tests/test_lite_seating.py)、[`test_lite_failed_candidate_does_not_replace_entry_or_consume_marks`](GCWM/tests/test_insert_options.py)、[`test_lite_draft_clear_keeps_explicit_entry_available`](GCWM/tests/test_insert_options.py)。

- **2026-12-18 · Lite v125**　`views` 或 `paired_views` 各值可用选中的实测行，按插入方向重新计算原始点对。混合裸坐标仍需给出步号。见 [`test_selected_marks_keep_uncertainty_and_projection_provenance`](GCWM/tests/test_visual_batch.py)。

- **2026-12-17 · Lite v125 精简校验**　当前各对测量全部通过后，旧标点失败或改总深度不再要求重复标注。推进到位不强制结束 Python 轮次。无测量推进仍需入口证据，纠偏后仍需新观察。见 [`test_lite_current_measured_insert_supersedes_incomplete_marks`](GCWM/tests/test_lite_motion.py)、[`test_changed_measured_stroke_reuses_valid_current_pairs`](GCWM/tests/test_v125_insert_feedback.py)、[`test_lite_unmeasured_insert_uses_requested_geometry`](GCWM/tests/test_lite_motion.py)。

- **2026-12-17 · v125 修复**　`total_depth_m` 为从入口起的总深度，与 `depth` 二选一。修改后明确提示重新核对接触点，保留真实松爪限制。要求复核时 `action_allowed=False`，`recovery` 提供手、步、用途及可得的前后深度。预检、执行拒绝和事件日志一致。见 [`test_departed_seat_does_not_mask_changed_insert_plan`](GCWM/tests/test_v125_insert_feedback.py)、[`test_changed_measured_stroke_reuses_valid_current_pairs`](GCWM/tests/test_v125_insert_feedback.py)、[`test_total_depth_alias_preserves_measured_insert`](GCWM/tests/test_v125_insert_feedback.py)。

- **2026-12-16 · v125**　Lite 改过配合深度或几何后，指出哪些参数已变化，并提示按最终参数预检、复核接触、原参数执行。12 月 18 日起允许在原位仅变更总深度时重新核对已有标记。离座后的保护见 [`test_departed_seat_does_not_mask_changed_insert_plan`](GCWM/tests/test_v125_insert_feedback.py)。

- **2026-12-16 · Lite 帮助文档**　补充两种模式的接触证据要求。标准版要求当前接触检查，Lite 的推进可复用所有配对均合格的当前测量。显式发起的检查仍须通过。仅修正文档。见 [`test_lite_current_measured_insert_supersedes_incomplete_marks`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · Lite**　当前视角下所有配对已通过测量时省去额外标点。无测量推进会在预检提示缺少接触证据，途中掉件仍暂停。见 [`test_lite_measured_insert_reports_drop_without_certifying_seat`](GCWM/tests/test_lite_motion.py)、[`test_lite_unmeasured_insert_uses_requested_geometry`](GCWM/tests/test_lite_motion.py)。

- **2026-12-16 · v122 迭代 17**　插入段的跟踪补偿与 `move_both` 使用相同的逐轴进度判断。只在原有接触许可内复查剩余行程。见 [`test_contact_rechecked_on_settling`](GCWM/tests/test_contact_settling.py)。

- **2026-12-16 · v122 迭代 16**　清除过尖端登记后仍拒绝手填偏移。提示区分需要重测与可以使用同一登记点两种状态，避免把主动清除报告为已发生滑移。见 [`test_paired_insert_release_and_subsequent_single_tip_slip`](GCWM/tests/test_robodojo_colour.py)。

- **2026-12-16 · v122 迭代 15**　带载首段预检通过且尖端仍在入口外时，沿当前轴投影手指保护包络。若更深处可能碰到登记障碍，返回 `deeper_stroke_warning`，提醒核对实际所需深度。投影不决定目标深度、可达性或接触许可。每个路点的跟踪补偿共用实测接触进度复核。见 [`test_shallow_insert_reports_deeper_finger_risk_without_authorizing_contact`](GCWM/tests/test_insertion_preview.py)、[`test_finger_overlap_uses_world_axis_and_registered_bounds`](GCWM/tests/test_insertion_preview.py)、[`test_contact_rechecked_on_settling`](GCWM/tests/test_contact_settling.py)。
- **2026-12-16 · v122**　预测值不充当独立对齐证据。允许可信尖端配合当前接触证据分段操作。若碰撞后缩小障碍，预检与执行均复查原外廓。见 [`test_projected_insert_cannot_verify_alignment`](GCWM/tests/test_projection_provenance.py)、[`test_registered_tip_and_real_contact_can_advance`](GCWM/tests/test_projection_provenance.py)。

**2026-12-15 · v120**　工作手沿用尖端及通道检查，同时监测对侧持物手。发生夹持异常后要求复核接触。

**v120 Bug 修复**　原先排除了插入手，现在每步检查保持夹持的工作手实测夹距。塌缩时本段暂停，`reached=False`，不生成落座依据。插入手不使用接触阶段的腕图变化判掉件，对侧手仍可使用两种信号。控制目标不能充当实测夹距。见 [`test_insert_loss_cannot_create_valid_seat`](GCWM/tests/test_retention_watch.py)、[`test_insert_contact_changes_only_suppress_the_working_wrist_view`](GCWM/tests/test_retention_watch.py)。

- **2026-12-15 · v118 Bug 修复**　已登记多对配合、滑移或对中状态时，普通路径预检即提示须使用 `robo.insert`。补交接触标点不绕过配合校验，实际推进仍须当前证据。[`test_registered_pairs_require_insert_before_contact_retry`](GCWM/tests/test_insertion_preview.py)。

- **2026-12-14 · v118 Bug 修复** 记录最近一次确认的直接推进位置和姿态。新证据仅适用于同一入口、方向、尖端偏移与容差。连续性中断后回到原位置也不能恢复局部授权。原始入口和多点配合复核继续使用原有几何。[`test_verified_travel_accepts_local_support_for_same_fit`](GCWM/tests/test_travel_contact.py)、[`test_changed_fit_cannot_reuse_local_travel_witness`](GCWM/tests/test_travel_contact.py)、[`test_local_travel_support_cannot_survive_leaving_and_returning`](GCWM/tests/test_travel_contact.py)。

- **2026-12-14 · v118 Bug 修复** 原先闭爪推送仅支持一次退清。现在单点、多点推送均支持分段撤离，沿用指端净空、推进轴分离和实测闭合要求。新推进不会接续旧撤离。[`test_push_exit_keeps_original_reference_and_accepts_current_pitch`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v118** 先前空爪推送退开后仍需回到插入位置才能完成张开。现在仅在实测夹距在推进前后和退出时均达到机械闭合位置、所有实测接触点都在指端范围、没有登记载荷或显式承托，且已保持腕姿直线退出并实测离开时，才解除旧支撑检查。仅有闭爪指令、薄物、侧移或复测存疑均不放行。[`test_only_measured_empty_pad_push_can_open_after_retreat`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v117** 提示明确使用 `views` 逐步纠偏，动作后复测所有配合点。内部探测发生在配对和滑移校验前，不能作为独立验收测量。运动、容差和接触判定保持不变。[`test_insert_probe_is_not_independent_milestone_evidence`](GCWM/tests/test_measurement_reuse.py)。

- **v102、v108** 每次只推进一个阶段。最后调姿后，按同一步至少两个视角逐对核对尖端与对应入口，不能用整体中心代替。
- **v109** 分段目标为距入口的累计深度。每段用新图确认各点进展，已登记的向内运动也须有当前接触证据。
- **v110** 单对、多对共用横向偏差区间，参考点轴向误差必须小于目标深度和剩余行程。
- **v111、v112** 检查尖端与入口标记的独立性，保存同帧首次有效参照。复制、整体平移、只改第二对均须复核。
- **v113** 配对参照跨视角和小幅方向变化保留，尖端随持物腕移动。执行前重验最新 `tip_offset`，已有预检不能授权过期偏移。成功推进后按实测入口约束释放。
- **回归约束** 临界误差必须复测，缓存预检后改标不能误推进。[`test_insert_uses_the_same_lateral_budget_for_one_or_more_pairs`](GCWM/tests/test_robodojo_colour.py)、[`test_direct_insert_uses_latest_tip_even_after_a_cached_preview`](GCWM/tests/test_robodojo_colour.py)。

## 场景与负载

<a id="robo-scene"></a>

### `robo.scene`

`robo.scene() -> dict`

**v127** Lite 显式声明接触但未指定 `part` 时，允许载荷在同一连续平面接触相邻保护余量，或同一指尖原位闭合跨过相邻接缝。指定部件、分离物体、台阶和实体穿透仍沿用原检查。[`test_same_plane_padding_survives_bound_sweeps_and_reordering`](GCWM/tests/test_contact_patch.py) · [`test_live_waypoint_checks_keep_the_same_contact_scope_as_preview`](GCWM/tests/test_contact_patch.py) · [`test_tip_can_close_across_seam_and_settle_in_same_stroke`](GCWM/tests/test_contact_patch.py)

- **v104** 按本局公开观测维护障碍和负载估计，换局清空。预检和执行共用几何，执行中按关节反馈复查。`contact` 例外只对本次指定手、部位、障碍及路径区间有效。
- **回归约束** 轨迹偏离时在下一指令前复查，接触许可不得扩大范围。[`test_deviation_is_checked_before_next_command`](GCWM/tests/test_scene_motion.py)、[`test_contact_is_limited_to_named_fingers_and_motion_interval`](GCWM/tests/test_robodojo_scene.py)。

<a id="robo-protect"></a>

### `robo.protect`

`robo.protect(name: str, center, size, margin: float = 0.01, *, yaw_deg=0.0, parts=None) -> dict`

- **2026-12-22 · Lite v127 Bug 修复**　登记顺序不再影响高度对照。仅按已关联物体提示顶高差，保护盒和原碰撞检查保持不变。见 [`test_measured_boundary_compares_before_or_after_registration`](GCWM/tests/test_height_evidence.py)。

- **2026-12-22 · Lite v126**　静态保护盒相对夹爪的间距曾包含额外 1.5 mm。现在保留保护盒的 `margin`、夹爪实体外包络和整段行程。验算间距 3 mm 时，2 mm 余量通过，4 mm 余量拦截。见 [`test_lite_scene_honors_margin_once_across_a_finger_stroke`](GCWM/tests/test_lite_slide_clearance.py)。

- **2026-12-22 · v126**　可按局部尺寸、绕世界 Z 的角度和局部部件登记刚体，部件之间留空。接触只作用于一个部件，可用 `contact.part` 指定从零开始的编号。Lite 保留旧外框及未确认中心的提示，移除其虚拟碰撞。当前障碍及可靠测量继续参与路径检查。见 [`test_lite_prior_extent_is_advisory_but_current_shape_blocks`](GCWM/tests/test_proxy_guard.py)、[`test_lite_candidate_only_updates_the_notice`](GCWM/tests/test_proxy_guard.py)、[`test_implicit_permission_cannot_jump_across_a_gap_during_one_move`](GCWM/tests/test_oriented_obstacles.py)。

- **2026-12-16 · v122**　原来同一工作手碰撞后可原位缩小障碍直接通过。现在复核原实体外廓，路线确实受影响时要求复测。原有安全余量可调，足尺寸拆分或绕开旧外廓仍可通过。见 [`test_reduction_after_a_block_rechecks_the_old_extent_on_the_actual_path`](GCWM/tests/test_proxy_guard.py)、[`test_uncontested_or_corrected_geometry_is_usable`](GCWM/tests/test_proxy_guard.py)。

**2026-12-15 · v121**　正式运行先登记物体。整件用已登记名称、别名或编号，分盒用 `名称/部件` 或 `编号/部件`。各部件共享物体身份，独立保留几何与接触权限。正式图谱中按声明归属，停用按切片形状推断身份。见 [`test_optional_part_lookup_resolves_parent_only`](GCWM/tests/test_scene_catalog.py)、[`test_part_never_replaces_or_suppresses_whole_object_fit`](GCWM/tests/test_scene_graph.py)。

**2026-12-15 · v120**　登记或拆分保护盒不会把实体标成已经移动。相符的连续分片可用于历史受阻归类。

**v120 Bug 修复**　新增和更新保护盒都复核已有的有效定位，先定位和先登记应一致。见 [`test_protection_is_independent_of_write_order`](GCWM/tests/test_scene_memory.py)。

- **v104** 按名称登记或更新世界轴对齐盒，中心、完整三轴尺寸和余量均以米计。按实体分盒，给孔和通道留空。
- **v114** 可将已登记的可移动盒指定为 `preview_layouts` 的比较对象，实际搬移后须重测并更新。
- **回归约束** 登记仅对本局生效，预检和执行均须检查受保护物体。[`test_protected_scene_is_local_and_blocks_preview_and_execution`](GCWM/tests/test_robodojo_colour.py)。

- **v119 · Slide** 头部前后图足以确认跟随且偏转在保护余量内时，按测量更新中心。证据不足时要求用实际观测更新同一物体，重复旧位置不算进展。[`test_slide_uses_current_frames_and_reports_measured_travel`](GCWM/tests/test_slide_motion.py)。

- **v119 追加修复**　取代上述仅更新中心的规则。根据初始尺寸和累计角度重算世界轴范围。保护盒可以扩大，重发旧尺寸不能抹掉已测偏转。写入坐标本身不确认跟随，预测位移恰好吻合也不能授权。[`test_small_rotations_block_the_fourth_stroke`](GCWM/tests/test_slide_pose.py)、[`test_repeated_protect_preserves_rotated_bounds`](GCWM/tests/test_slide_pose.py)、[`test_same_cell_forecast_is_not_visual_evidence`](GCWM/tests/test_slide_motion.py)。

<a id="robo-unprotect"></a>

### `robo.unprotect`

`robo.unprotect(name: str) -> dict`

- **2026-12-16 · v122**　显式移除仍生效。保留最近碰撞时的实体范围，用于工作手不动时重新登记、缩薄或拆分后的比对。见 [`test_explicit_removal_ignores_unrelated_preexisting_inner_boxes`](GCWM/tests/test_proxy_guard.py)。

**2026-12-15 · v120**　删除代理时清除其临时补充保护。保留旧快照和无实际运动期间的受阻原因。

**v120 Bug 修复**　恢复旧盒时，根据仍有效的定位重新生成保护。实际抓取后失效的位置不会恢复。见 [`test_inconclusive_view_cannot_erase_bounds_but_real_contact_invalidates_them`](GCWM/tests/test_scene_memory.py)。

- **v104** 按名称移除过期静态盒。物体转为随手载荷时移除旧位置，避免留下重复障碍。
- **回归约束** 只删除指定登记，不得通过修改返回快照改写真实登记。[`test_local_registry_snapshot_validation_and_removal`](GCWM/tests/test_robodojo_scene.py)。

<a id="robo-payload"></a>

### `robo.payload`

`robo.payload(arm: str, size, offset=(0.0, 0.0, 0.0), margin: float = 0.0, *, parts=None) -> dict`

- **2026-12-22 · v126**　载荷可携带局部部件，运动中按各部件姿态计算碰撞。见 [`test_payload_opening_is_free_and_its_wall_sweeps_a_thin_obstacle`](GCWM/tests/test_oriented_obstacles.py)。

**2026-12-16 · v122 · 迭代 10**　该接口仍登记 TCP 轴对齐盒。工具支持与世界盒交替更新，后一次登记替换前一次的坐标轴。[`test_legacy_load_replaces_world_axes`](GCWM/tests/test_world_payload.py)。

- **2026-12-16 · v122 迭代 8**　新夹持不继承上一次的载荷尺寸、偏移或支撑声明。已有载荷记录转为待复核，重新登记后才恢复估计，后端实体碰撞盒仍保留。见 [`test_new_gripper_target_does_not_inherit_old_support_or_load_fit`](GCWM/tests/test_scene_graph.py)、[`test_handoff_receiver_prefers_giver_over_previous_grasp`](GCWM/tests/test_scene_graph.py)。

**2026-12-15 · v120**　载荷尺寸及相对偏移关联到抓持周期，握持异常后标为待复核。

- **v104** 按手登记刚性盒。尺寸与工具中心到物体中心的偏移以夹爪局部坐标、米为单位，随腕姿变换。滑移或交接后重新登记。
- **v106** 已登记载荷的手不参与空腕取景。
- **回归约束** 两端清空仍须检查中途扫掠、桌面和另一负载。[`test_payload_moves_with_tcp_and_sweeps_between_clear_endpoints`](GCWM/tests/test_robodojo_scene.py)、[`test_payload_table_handoff_and_other_payload`](GCWM/tests/test_robodojo_scene.py)。

<a id="robo-payload_world"></a>

### `robo.payload_world`

`robo.payload_world(arm: str, center, size, margin: float = 0.0, *, yaw_deg=0.0, parts=None) -> dict`

- **2026-12-22 · v126**　复用世界盒的方向和部件，按当前腕姿转为手内坐标。见 [`test_protect_and_payload_world_preserve_local_shape`](GCWM/tests/test_preview_layouts.py)、[`test_attachment_rotation_handoff_and_placement_transform_local_parts_once`](GCWM/tests/test_oriented_obstacles.py)。

**2026-12-16 · v122 · 迭代 10**　可选的世界坐标载荷登记。中心、三轴全长和余量均按当前世界坐标系以米传入。根据同一时刻实际腕姿保存 TCP 局部偏移和盒轴，沿途整体刚性旋转。不会移除静态障碍、确认抓住物体、确认支撑或派发动作。换手、相对转动或滑移后须重新测量。原有 `payload` 的参数仍是 TCP 局部值。

- **回归约束** 世界盒八个角点、余量与图谱记录一致。仅重登记不授权释放，不修改另一只手的载荷。[`test_world_box_round_trip_and_graph`](GCWM/tests/test_world_payload.py)、[`test_pickup_box_tracks_orientation_offset_and_padding`](GCWM/tests/test_layout_pickup.py)。

<a id="robo-clear_payload"></a>

### `robo.clear_payload`

`robo.clear_payload(arm: str) -> dict`

- **2026-12-19 · Lite v126 Bug 修复**　允许先清理旧载荷再确认本次掉件，或确认后再清理。清理本身不证明掉件。重新登记载荷会使旧分离证据不再适用。见 [`test_repeated_separation_cannot_clear_a_new_payload`](GCWM/tests/test_lite_retention.py)、[`test_fresh_separation_can_renew_expired_confirmation_before_cleanup`](GCWM/tests/test_lite_retention.py)。

- **2026-12-17 · Lite v125 Bug 修复**　已释放的空手可先清载荷或先清尖端。仅删除保护盒不能证明处于空手状态。见 [`test_lite_completed_release_cleanup_is_idempotent`](GCWM/tests/test_lite_release_flow.py)。
- **2026-12-17 · Lite v125 精简校验**　移除载荷不解除实测掉件保护。试松后按任一顺序清理已失效的记录均可继续原地张爪。见 [`test_lite_measured_collapse_is_not_a_trial_release`](GCWM/tests/test_lite_release_flow.py)、[`test_lite_can_finish_opening_without_another_picture`](GCWM/tests/test_lite_release_flow.py)。

- **2026-12-16 · v125**　清除碰撞载荷本身不能解除异常保护。Lite 实测掉件并确认空爪后允许原地恢复，保留碰撞检查。见 [`test_recovered_hand_still_checks_collision_before_opening`](GCWM/tests/test_lite_retention.py)。

**2026-12-16 · v122 · 迭代 10**　部分张开后移除世界载荷时，用含余量的角点在指向轴上的最近投影计算撤离所需距离。[`test_near_face_projects_the_padded_box_on_withdrawal`](GCWM/tests/test_world_payload.py)。

**2026-12-15 · v120**　撤销载荷几何不会自动证明空爪或放置成功。

- **2026-12-15 · v118 Bug 修复**　只清除载荷不解除抓持保护。确认掉件后，清除对应载荷才完成恢复。重新登记载荷、动作或抓持周期变化后旧确认无效。[`test_loss_confirmation_is_bound_to_the_original_motion`](GCWM/tests/test_empty_recovery.py)。

- **2026-12-14 · v118 Bug 修复** 卸载时记录的近侧边界在连续短退间保持不变。部分张爪后可分段退清，重新登记载荷再清除或出现滑移疑点均不能续用旧参照。[`test_staged_exit_loses_authority_on_new_evidence`](GCWM/tests/test_withdrawal.py)、[`test_split_exit_uses_measured_progress_even_when_target_reached`](GCWM/tests/test_withdrawal.py)。

- **2026-12-14 · v116** 之前局部释放撤离后仍绑定旧支撑。现在先保存该载荷的近侧边界，待实测手指退出并留有余量，才清理旧支撑和旧抓取授权。单独调用不会授权开合。[`test_checked_partial_release_can_open_after_measured_withdrawal`](GCWM/tests/test_withdrawal.py)。

- **v104** 确认释放后显式清除该手的随动盒，按实测落点登记静态保护后再撤离。
- **回归约束** 只清除指定手的负载，保留其他场景记录。[`test_local_registry_snapshot_validation_and_removal`](GCWM/tests/test_robodojo_scene.py)。

## 观测与定位

<a id="robo-task"></a>

### `robo.task`

`robo.task -> str`

- **v114 基线** 读取当前布局的任务指令。策略不依赖隐藏的任务名、种子或布局编号。
- **回归约束** 任务卡保留用户目标，不泄露评测标识。[`test_the_task_card_names_neither_the_task_nor_the_seed`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-state"></a>

### `robo.state`

`robo.state(step: int = -1) -> State`

- **2026-12-23 · Lite v127**　每次显式读取仍查询后台。只合并同一 Python 单元中参数和状态均相同的连续成功日志，按索引取最后一次累计 `count`，缺省为 1。结果中 `calls` 统计实际调用，`call_records` 统计归档行数。见 [`test_changed_state_failed_probe_and_distinct_frame_do_not_share_a_record`](GCWM/tests/test_read_journal.py)、[`test_result_counts_calls_separately_from_compacted_records`](GCWM/tests/test_episode_result.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　`state.frame_step` 与 `state.step` 都指动作端点，可传给图像接口的 `step`。见 [`test_transfer_close_reports_actual_giver_check_and_keeps_motion`](GCWM/tests/test_lite_decision_feedback.py)。

- **v114 基线** 读取指定动作端点的双臂状态。`step=0` 表示初始状态，`-1` 为最新端点。动作步号与实际仿真步数分开记录。
- **v114 复核 · 2026-12-13** 已执行或执行步数未知的动作发生异常后，旧快照失效。若底层动作已下发但尚未记下端点，读取最新状态时先重新观测并记录。按步号读取历史状态不得将该状态用作当前控制反馈。[`test_grip_uses_current_opening_after_lost_reply_or_history`](GCWM/tests/test_robodojo_colour.py)、[`test_unknown_motion_requires_successful_refresh_before_wait`](GCWM/tests/test_robodojo_colour.py)。
- **回归约束** 读取保持只读，复核证据与同一步状态配对。[`test_pure_feedback_pairs_motion_endpoint_with_image_without_reading_state_again`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-demo"></a>

### `robo.demo`

`robo.demo(example: int = 1, frames: list[int] | None = None, *, start: int | None = None, end: int | None = None, count: int | None = None) -> dict`

- **v114 基线** 查看官方示范概览，按帧号或区间读取细节。可用性写在任务卡里。
- **回归约束** 查示范不推进环境，不改变其他场景的固定提示。[`test_demo_through_agent_tool_is_read_only`](GCWM/tests/test_robodojo_colour.py)、[`test_demo_availability_changes_only_the_task_card`](GCWM/tests/test_play.py)。

<a id="robo-image"></a>

### `robo.image`

`robo.image(camera: str = 'cam_head', *, resolution: str = 'high', step: int = -1) -> Any`

- **2026-12-22 · Lite v127**　已交付的相同原图可在请求中以文字引用。各端点仍在发送成功后分别获得读取权限，命中候选缓存也须实际读取该帧。见 [`test_previous_rgb_is_reversible_when_current_overview_is_present`](GCWM/tests/test_lite_image_reuse.py)、[`test_detection_checks_delivered_pixels_even_on_cache_hit`](GCWM/tests/test_vision_api.py)。

- **2026-12-18 · Lite v125 提示**　将图片首帧和最新端点的步号写入共用观察说明。仍只能读取已送达图像。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-14 · v118** `show` 同轮预约原图不会改变读取时机。须等对应图像成功送达后才可读取，过滤掉的视角不能据此获得权限。[`test_show_after_motion_never_requests_an_unseen_intermediate_frame`](GCWM/tests/test_views.py)。

- **v10 基线** 按相机与动作端点读取已送达的原始 RGB 数组。最新端点图仍在等待送达时不能回退为旧图。
- **回归约束** 未送达图像不可读。[`test_the_colour_robot_reads_the_same_api_without_depth`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-show"></a>

### `robo.show`

`robo.show(camera: str = 'cam_head', *, step: int = -1, sim_step: int | None = None) -> None`

- **2026-12-22 · Lite v127**　扩展同帧引用。跨步仅在同相机原图字节完全相同、原图已发且仍在本次请求内、新步同批附总览时复用。保留当前步号，单独回查、诊断图和像素改变仍发图。见 [`test_endpoint_alias_requires_earlier_same_camera_and_current_overview`](GCWM/tests/test_lite_image_reuse.py)、[`test_previous_rgb_is_reversible_when_current_overview_is_present`](GCWM/tests/test_lite_image_reuse.py)。

- **2026-12-18 · Lite v125 Bug 修复**　原图只有在同一步、同相机、实际图片内容相同且前图已送达并仍在本次上下文时才改用引用。历史图被淘汰后恢复后图。检查点、带诊断图和裁切拼图继续独立发送。见 [`test_lite_retained_original_is_referenced_and_recovers_after_eviction`](GCWM/tests/test_lite_image_reuse.py)、[`test_different_or_undelivered_images_are_kept`](GCWM/tests/test_lite_image_reuse.py)。

- **2026-12-14 · v118** 过去必须等动作总览返回后再另起一轮索取原图。现在可在同一 Python 调用的最后一次动作后按相机请求原图，随该端点的自动总览返回，重复相机只附一次。再次运动会取消前一个端点的请求。此操作不提前授权读图，也不增加历史帧或中间帧权限。[`test_show_with_motion_delivers_original_once_without_early_access`](GCWM/tests/test_views.py)。

- **v10 基线** 重新展示已送达的端点或指定仿真帧，不能借此扩大可见历史范围。
- **回归约束** 审核者看过的画面不会自动授权主控读取。[`test_show_current_does_not_grant_actor_access_or_expose_filtered_history`](GCWM/tests/test_review_vision.py)。

<a id="robo-artifact"></a>

### `robo.artifact`

`robo.artifact(name: str, *, step: int = -1) -> bytes`

- **v114 基线** 按名称取已送达端点的相机 PNG 字节。
- **回归约束** 不能通过文件名访问未送达的中间帧。[`test_lookup_and_failure_review`](GCWM/tests/test_views.py)。

<a id="robo-sim_frames"></a>

### `robo.sim_frames`

`robo.sim_frames(step: int = -1, *, sim_step: int | None = None) -> list[dict[str, Any]]`

- **v114 基线** 在动作步内按 `sim_step` 读取已送达帧。过滤后编号可以不连续。
- **回归约束** 归档存在的帧仍需已送达才能读取，返回图像保留原始尺寸。[`test_the_tools_step_roboDojos_client_through_the_bridge`](GCWM/tests/test_robodojo_colour.py)、[`test_lookup_and_failure_review`](GCWM/tests/test_views.py)。

<a id="robo-inspect_views"></a>

### `robo.edges`

`robo.edges(roi=None, camera='cam_head', *, step=-1, direction='any', limit=8, overlay=True) -> dict`

- **2026-12-22 · v127**　同一张图重复取数曾产生新编号，按标注图选线时可能找不到原编号。按相机、端点、裁剪范围、像素与有效参数复用最近 16 组非空结果，空检测不挤掉已有编号。显式绘图仍可重复请求。见 [`test_detection_reuses_ids_across_display_and_numeric_calls`](GCWM/tests/test_vision_api.py)、[`test_candidate_scope_rejects_stale_mixed_evicted_and_undelivered_sources`](GCWM/tests/test_vision_api.py)。

- **2026-12-18 · Lite v125 提示**　补充水平、竖直和不限方向的取值，避免猜测枚举名。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-17 · Lite v125 精简校验**　正整数 `limit` 超过 12 时取 12，未交付原图和非法区域仍拒绝。见 [`test_lite_large_limit_returns_the_same_bounded_candidates`](GCWM/tests/test_vision_api.py)。

- **2026-12-16 · Lite**　原先需要手工选点。现在可在已交付的 RGB 端点上按方向检测线段，返回编号、原图行列坐标、长度、支持点数、拟合残差和明暗变化方向。默认提供编号图。裁剪框为左上到右下的像素坐标，右下边界不含在内。
- **回归约束**　修改返回值不应改写原始坐标。跨轮可选择同一帧的不同边，不能读取尚未交付的原图。见 [`test_edge_selection_keeps_original_pixels_and_alternatives_independent`](GCWM/tests/test_vision_api.py)、[`test_candidate_scope_rejects_stale_mixed_evicted_and_undelivered_sources`](GCWM/tests/test_vision_api.py)。

### `robo.contours`

`robo.contours(roi=None, camera='cam_head', *, step=-1, shape='auto', limit=8, overlay=True) -> dict`

- **2026-12-22 · v127**　和 `edges` 一起复用同帧检测结果及内部完整轮廓，返回独立副本。视角、区域、形状筛选或像素改变后重新计算。见 [`test_detection_scope_includes_camera_frame_filter_limit_and_crop`](GCWM/tests/test_vision_api.py)、[`test_detection_reuses_ids_across_display_and_numeric_calls`](GCWM/tests/test_vision_api.py)。

- **2026-12-19 · Lite v126**　将高密度外沿保留在当前图像对应的候选批次中。回包仍为简化显示点，历史编号不能用于新端点。见 [`test_contour_ids_keep_dense_boundary_private_and_scoped_to_frame`](GCWM/tests/test_outline_vision.py)。

- **2026-12-18 · Lite v125 提示**　列出自动、轮廓、椭圆和矩形四种形状，支持直接指定拟合类型。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-17 · Lite v125 精简校验**　与 `edges` 共用候选上限处理。请求超过 12 个时返回前 12 个。见 [`test_lite_large_limit_returns_the_same_bounded_candidates`](GCWM/tests/test_vision_api.py)。

- **2026-12-16 · Lite**　可提取多个轮廓并查看编号，保留各自的轮廓点、表观中心与面积。支持通用轮廓、矩形、椭圆和自动分类。
- **回归约束**　轮廓中心有投影偏差，中心距必须标明条件，禁止与直线混合测量。见 [`test_contour_selection_uses_conditional_centers_only`](GCWM/tests/test_vision_api.py)。

<a id="robo-measure_candidates"></a>
### `robo.measure_candidates`

`robo.measure_candidates(candidates: list, *, step: int, overlay: bool = False) -> list`

- **2026-12-23 · v127**　新增 `before`、`after` 同序特征对照，可传 `axis` 和 `arm`。避免用机械臂位移代替物体进展，单固定视角仅比较像素，不同机位缺少视差或对应点矛盾则保留未知。结果不改变执行权限。见 [`test_fixed_camera_only_reports_pixels_and_rejects_moved_viewpoint`](GCWM/tests/test_visual_progress.py)、[`test_stationary_feature_when_hand_moves_is_not_mistaken_for_axial_progress`](GCWM/tests/test_visual_progress.py)。

- **2026-12-23 · v127**　新增 `observations` 分支，静止特征可跨历史帧和相机比较。联合计算三角化、各视角对的重投影残差和可选平面交点。历史结果只供规划，不能覆盖当前证据。见 [`test_historical_same_camera_combines_all_views_and_planes_without_evidence`](GCWM/tests/test_view_comparison.py)、[`test_pair_cannot_hide_conflicting_third_observation_or_shift_neighbor`](GCWM/tests/test_view_comparison.py)。

**v127** `register=[current,target]` 按完整轮廓估计先绕 `pivot_xy_mm` 旋转 `yaw_delta_deg` 再平移 `delta_xy_mm` 的修正量。只有目标可引用历史帧。对称轮廓不指定唯一方向。`placement=[moving,support]` 用平面和可选尺寸计算倾角、偏心和底面边缘间距。两者均为比较估计，不写入验收或抓持状态。[`test_registration_avoids_ambiguous_angle_and_mismatch`](GCWM/tests/test_outline_registration.py) · [`test_comparison_candidates_are_not_permissions_or_graph_updates`](GCWM/tests/test_outline_registration.py)

- **2026-12-22 · Lite v127**　按方向比较尖端和入口的候选可选填 `back_rc`，各视角另标物体轴上的后端点。在原有 `lateral_delta_xyz` 旁附 `axis_fit`，给出倾角及其误差，缺少独立证据时说明原因。见 [`test_axis_fit_reports_transverse_offset_and_tilt_without_grants`](GCWM/tests/test_fit_feedback.py)。

- **2026-12-21 · v126 · 剪影触边**　`shape="silhouette"` 的主轮廓触及 ROI 时，允许在当前图像内仅向触边侧外扩最多 4 像素并重试一次。核对原框内前景重合及新增部分的连通性，保留调用方参数、原图坐标、测量误差与原验收语义。无法确认同一轮廓或仍被裁切时返回 `unknown`。见 [边界对照](GCWM/tests/test_visual_row_feedback.py) 和 [双视角估高](GCWM/tests/test_outline_stereo.py)。

- **2026-12-21 · Lite v126**　按分支提示没有参与计算的显式选项。三角化不推断间距合格。补充裁切方向、缺闭合轮廓的来源和过期帧对照。当时不自动扩大框，剪影触边处理见上条。见 [测量反馈测试](GCWM/tests/test_visual_row_feedback.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　打印时按请求显示一个综合判断。限定间距时保留 `spacing_review`，完整包含时给出 `containment_review` 与余量区间。`dict(row)` 可查看原始假设与测量细节。见 [`test_spacing_print_follows_combined_conclusion_and_preserves_details`](GCWM/tests/test_outline_display.py)。

- **2026-12-19 · Lite v126**　当前双视角不足时，可在未移动的物体上复用已交付的历史腕图，记录来源和时刻。接触、轮廓变化或当前视角冲突时跳过。旧头图受机械臂遮挡的估计只供参考。有间距范围时 `spacing_review` 汇总各假设覆盖的区间、限制和未确认项，保留原始测量与候选，不产生动作授权。见 [`test_stable_boundary_uses_real_delivered_history_once_per_batch`](GCWM/tests/test_outline_history.py)、[`test_unsafe_history_has_no_estimate_or_new_approval`](GCWM/tests/test_outline_history.py)、[`test_explicit_spacing_range_reports_limits_without_overriding_geometry`](GCWM/tests/test_outline_spacing_review.py)。

- **2026-12-19 · Lite v126**　轮廓可指定已登记的 `object_id` 并省略 `z`，像素与对象不符时不代入。保留显式平面，用 `graph_check` 独立列出重算值及来源。保护盒估计不视作实测。给出 `base_z`（米）和 `base_error_mm` 时可将双视角结果关联到支撑面。没有区域内界时只提供物体信息。见 [`test_explicit_id_never_replaces_observed_identity_or_user_supplied_plane`](GCWM/tests/test_outline_memory.py)、[`test_missing_destination_keeps_reusable_source_without_inventing_inside`](GCWM/tests/test_outline_memory.py)。

- **2026-12-19 · Lite v126**　头图能定位轮廓但第二视角不足或判定临界时，每批最多推荐一个 `observer_option.move_both`。只建议空闲腕，沿用现有碰撞预检，预估覆盖率不代表实拍可见。无候选时仍返回原测量。见 [`test_observer_move_is_preflighted_without_actor_search_or_motion`](GCWM/tests/test_outline_observer.py)、[`test_one_option_per_batch_and_no_learning_between_candidates`](GCWM/tests/test_outline_memory.py)。

- **2026-12-19 · Lite v126 Bug 修复**　对每条图像轮廓，沿原标点射线试算不同高度，在同一步其他 RGB 图上检查边缘匹配。可信时附 `second_view`，按 A、B 列出支持测高的相机、`z`、`z_error_mm` 和覆盖率，并按新高度重算间距或包含余量。保留原结果及误差预算。视差不足、重复边缘或视角相互矛盾时保留原高度。见 [`test_height_matches_plane_on_either_side_of_the_initial_hypothesis`](GCWM/tests/test_outline_stereo.py)、[`test_disagreeing_witness_cameras_do_not_select_a_winner`](GCWM/tests/test_outline_stereo.py)、[`test_stereo_is_separate_and_height_error_is_retained`](GCWM/tests/test_outline_regions.py)。

- **2026-12-19 · Lite v126 Bug 修复**　当前包含目标已有唯一内界时，可传 `outlines=[物体轮廓]` 并省略 `axis` 和 `limits_mm`。内界可来自此前提交的世界坐标多边形，或明确登记的可用区域。提交的边界仅在同一步、同一目标、同一物体与区域且物理、几何状态未变时复用。多个冲突内界不会按最有利结果选取。见 [`test_reuse_only_at_bound_endpoint_and_goal`](GCWM/tests/test_outline_regions.py)、[`test_competing_regions_never_select_a_favorable_candidate`](GCWM/tests/test_outline_regions.py)。

- **2026-12-19 · Lite v126 提示**　固定 Prompt 在观察段增加轮廓调用示例（+45 tokens）。`robo.measure_candidates([dict(camera=cam,outlines=[A,B],axis=[dx,dy],limits_mm=[lo_mm,hi_mm])],step=s)[0]` 返回 A 到 B 的有向间距判定 `spacing`。A、B 各自给出 `roi`、`shape`、`z` 和 `z_error_mm`。核对包含关系时用 `B=dict(xy=inner_polygon_m,error_mm=e)`，省略 `axis` 和 `limits_mm`，读取 `containment`。见 [`test_lite_outline_examples_measure_spacing_and_whole_region_fit`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-19 · Lite v126 Bug 修复**　原结果只给出指定高度下的间距与误差。新增 `height_sensitivity`，按 A、B 顺序返回固定标点下各自升高 1 mm 的平面位移上界 `max_xy_mm_per_mm`，指定轴时另给有符号的间距变化 `axis_gap_mm_per_mm`。固定 `xy` 的变化为零。省略 `z_error_mm` 时提示该项按零计，已提供的高度误差仍只计一次。见 [`test_fixed_marks_predict_each_height_effect_without_changing_the_error`](GCWM/tests/test_outline_vision.py)、[`test_explicit_height_error_counts_once_and_world_xy_does_not_move`](GCWM/tests/test_outline_vision.py)。

- **2026-12-19 · Lite v126 Bug 修复**　新增 `center_margin_mm` 表示 A 的面积质心相对 B 的有符号余量。质心在内但整圈越界或仍处于误差带时，`containment_note` 说明差异。仅用 `containment_margin_mm` 和 `error_mm` 判定整圈是否在内，保留原有执行条件。见 [`test_centroid_is_only_a_diagnostic_and_ignores_vertex_density`](GCWM/tests/test_outline_geometry.py)。

- **2026-12-19 · Lite v126**　批量行支持 `outlines=[物体, 参照]`。按各自的 `z` 和 `z_error_mm` 投影轮廓，可用 `axis` 和 `limits_mm` 比较有向间距，也可提供世界坐标 `xy` 区域查询带符号的最小余量。结果仅作参考，不签发证据编号。见 [`test_boundary_crosses_despite_interior_center_and_overlay_only_changes_display`](GCWM/tests/test_outline_vision.py)、[`test_compare_different_planes_and_propagate_axis_uncertainty`](GCWM/tests/test_outline_vision.py)。

- **2026-12-18 · Lite v125 提示**　原说明仅在接口清单末尾。现在观察段给出多组点和区域的批量入口，接口注释区分整行复用、具名接触标记以及验收所需的编号。见 [`test_lite_batch_example_reuses_selected_pixels_across_python_calls`](GCWM/tests/test_visual_batch.py)。

- **2026-12-18 · Lite v125**　每项可给 `views={camera:rc}` 或同序多点以求三维位置和重投影误差，追加 `direction` 测量点对间距。也可给 `camera,roi` 搜索候选边，或 `camera,marks={name:rc}` 登记具名标点。按原顺序返回，同一相机和区域的标点共图编号。
- **回归约束**　单项失败不丢其它候选，同组内坏点不移动序号。未选候选不登记作验收依据，投影不能转为视觉实测。见 [`test_visual_batch_preserves_order_and_isolates_bad_points`](GCWM/tests/test_visual_batch.py)、[`test_selected_marks_keep_uncertainty_and_projection_provenance`](GCWM/tests/test_visual_batch.py)。

### `robo.measure`

`robo.measure(pairs, *, plane=None, pixel_error_px=2.0, overlay=False, record=None) -> dict`

- **2026-12-22 · Lite v127**　`record=(obj,grasp_part)` 明确选定两条对边时，保留当前多视角实测共同可见段的中间截面，供 `preview_pick` 复用。单平面假设、冲突、复测失败或运动后均不自动提供抓点。见 [`test_pick_reuses_only_current_selected_stereo_edges`](GCWM/tests/test_preview_pick.py)。

- **2026-12-22 · Lite v127**　单个选定方案实测为 `measured` 后，已发过的检测图可在原有压缩点优先回收。备选比较、有条件估计和不确定测量不触发优先回收，后续重新索图仍返回原编号。见 [`test_only_explicit_stereo_measurements_mark_detector_images_captured`](GCWM/tests/test_vision_api.py)、[`test_measured_picker_retires_at_existing_cuts_only`](GCWM/tests/test_lite_image_reuse.py)。

- **2026-12-19 · Lite v126 Bug 修复**　共同平面上的 `outline` 同步区分面积质心余量与完整轮廓余量。质心在内时仍报告跨界及临界情况，保留原始中心距。见 [`test_centroid_is_only_a_diagnostic_and_ignores_vertex_density`](GCWM/tests/test_outline_geometry.py)。

- **2026-12-19 · Lite v126**　单视角两条轮廓指定共同平面时，额外在 `outline` 返回最近边界点、边距、包含余量和误差。原中心距离含义不变。见 [`test_contour_ids_keep_dense_boundary_private_and_scoped_to_frame`](GCWM/tests/test_outline_vision.py)。

- **2026-12-16 · Lite**　增加按编号比较候选的能力。每个相机选一对同类特征，用同序配对列表跨视角验证，用字典并列比较不同方案。支持高亮复看。仅保留最近 16 组非空检测，旧端点不可用于当前测量。单视角需给出世界坐标平面。误差只计像素与拟合影响。
- **回归约束**　默认不选优、不写图谱。仅单个有效方案可显式登记为参考。证据冲突不得自动更新保护盒或授权运动。见 [`test_lite_actor_selects_features_across_python_calls`](GCWM/tests/test_vision_api.py)、[`test_feature_memory_retains_conflict_without_granting_geometry`](GCWM/tests/test_vision_api.py)。

### `robo.inspect_views`

`robo.inspect_views(panels: list[dict]) -> dict`

- **2026-12-22 · Lite v127**　同批次中内容完全一样的观察拼图只发送一次像素。每个拼图标题和文件保留，跨批重新索取或像素不同仍发送原图。见 [`test_duplicate_inspection_preserves_both_labels_and_changed_pixels`](GCWM/tests/test_lite_image_reuse.py)。

- **2026-12-18 · Lite v125 提示**　拼图示例在每个面板内单独给 step，支持同一相机不同端点的对照。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-17 · Lite v125 精简校验**　`roi` 可替代 `bbox` 或 `box`，同一张图只接受一个裁剪框。见 [`test_inspection_groups_only_delivered_views_with_native_pixel_marks`](GCWM/tests/test_views.py)。

- **v10 基线** 合并 1–6 张已送达的画面，按输入顺序裁剪、标记，跳过并报告不可用图。`bbox` 为图像坐标框，`marks` 使用原图行列。
- **回归约束** 拼图缩放和裁剪不能改变标记的原图参照。[`test_inspection_groups_only_delivered_views_with_native_pixel_marks`](GCWM/tests/test_views.py)。

<a id="robo-intrinsics"></a>

### `robo.intrinsics`

`robo.intrinsics -> dict[str, dict[str, Any]]`

- **v10 基线** 只读属性返回各相机原始分辨率和固定内参，不查询机械臂状态。
- **回归约束** 移动腕部不改变内参。[`test_the_colour_robot_reads_the_same_api_without_depth`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-camera_meta"></a>

### `robo.camera_meta`

`robo.camera_meta(camera: str = 'cam_head', *, step: int = -1) -> dict[str, Any]`

- **2026-12-20 · Lite v126 · 回包消歧**　`extrinsic_direction="camera_to_world"` 指明外参方向。保留原矩阵、端点索引及姿态计算。见 [`test_camera_direction_does_not_change_calibration`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-18 · Lite v125 提示**　明确 step=0 指开局，可与最新步的相机标定比较。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **v10 基线** 按动作端点给出相机到世界的外参及内参。头部固定，腕部取对应历史位姿，中间仿真帧没有独立位姿查询。
- **v114 复核 · 2026-12-13** 查询历史相机参数只返回当步标定，不能把当时的腕姿与开度写回当前缓存。[`test_grip_uses_current_opening_after_lost_reply_or_history`](GCWM/tests/test_robodojo_colour.py)。
- **回归约束** 移腕后旧步标定保持不变。[`test_the_colour_robot_reads_the_same_api_without_depth`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-segment"></a>

### `robo.segment`

`robo.segment(text_prompt: str, camera: str = 'cam_head', min_score: float = 0.2) -> Segment`

- **2026-12-22 · v127 提示**　SAM3 文本用画面可见的颜色和形状，省去方位词。保留原始输入与分割阈值。见 [`test_sam3_appearance_guidance_matches_discoverable_docs`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-18 · Lite v125 提示**　明确命中后读取 centroid 和 area_px，避免把返回对象当作掩码或调用沙箱禁用的 help。见 [`test_lite_short_guide_keeps_camera_values_and_query_scope`](GCWM/tests/test_lite_prompt.py)。

- **v10 基线** 按可见特征和 `min_score` 分割当前相机画面，返回掩码和原图质心。匹配分数不保证物体身份。
- **回归约束** 远程分割须保持结果语义。[`test_remote_sam3_client_preserves_segmentation_result`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-locate"></a>

### `robo.locate`

`robo.locate(text_prompt: str, camera: str = 'cam_head', min_score: float = 0.2) -> ObjectSight`

- **2026-12-22 · Lite v127 Bug 修复**　多视角观测与保护盒底面和轮廓一致时，可在原中心提示内报告更高的顶面。接触后旧高度不再使用。见 [`test_locate_extends_existing_center_warning_without_overwriting_geometry`](GCWM/tests/test_height_evidence.py)。

- **2026-12-22 · v127 提示**　移除附带位置的示例，说明按 ID 定位时使用登记名称。图谱和定位行为不变。见 [`test_sam3_appearance_guidance_matches_discoverable_docs`](GCWM/tests/test_lite_prompt.py)。

- **2026-12-22 · v126**　定位没有验证抓取姿态。移除从轮廓短轴推导的 `grasp_yaw` 和顶部下探示例。旧调用若读取该字段，需自行选择夹爪方向。`long_axis_deg` 只表示轮廓长轴。保留高度估计、视角数和不确定性说明，各方向抓取均可规划。见 [`test_locate_describes_geometry_without_prescribing_a_grasp`](GCWM/tests/test_robodojo_colour.py)、[`test_the_geometry_of_a_turned_block`](GCWM/tests/test_robodojo_motion.py)。

- **2026-12-16 · v122 迭代 6**　多视角复测改变当前沿程复核的旧轮廓时，同步更新预检和图谱几何版本。仅改变未启用的旧盒、重复同一结果或测量无关物体均不因该项重置。公开签名和原有测量要求不变。见 [`test_only_a_change_to_the_effective_prior_revises_the_plan`](GCWM/tests/test_proxy_guard.py)、[`test_prior_extent_update_compares_active_geometry_and_ignores_identical_fit`](GCWM/tests/test_proxy_guard.py)。

- **2026-12-16 · v122 迭代 2**　未知名称曾触发无图动作诊断。现在只在纯输入错误时直接提示已登记编号或别名写法。已绑定的搜索词仍原样传给分割器，空结果不计作定位成功。见 [`test_identity_and_camera_input_errors_stop_without_motion_diagnosis`](GCWM/tests/test_iteration.py)。

- **2026-12-16 · v122**　可靠多视角定位含完整尺寸时可更新碰撞争议范围。单视角、缺失尺寸和其他物体的测量无法解除。见 [`test_uncontested_or_corrected_geometry_is_usable`](GCWM/tests/test_proxy_guard.py)。

**2026-12-15 · v121**　正式运行只接受已登记的物体描述、别名或编号。传入编号时，使用对应主名称请求分割。需要新的描述时先用 `robo.objects(aliases=...)` 绑定。检测结果不会新建物体。

Slide 复测可用对应整件的别名。若新测量与此前的跟随判断矛盾，立即停止继续推进。部件、邻近物体和多段归属不明的推移不能借用整件的测量。接触仍须指定原保护盒。见 [`test_slide_resolves_unique_whole_object_fit`](GCWM/tests/test_slide_scene_ids.py)、[`test_slide_alias_contradiction_revokes_followed_stroke`](GCWM/tests/test_slide_scene_ids.py)、[`test_slide_does_not_borrow_parent_or_neighbour_fit`](GCWM/tests/test_slide_scene_ids.py)、[`test_slide_rejects_ambiguous_active_strokes`](GCWM/tests/test_slide_scene_ids.py)。

**2026-12-15 · v120**　多视角结果与旧整件保护盒对照。新中心超出旧范围、尺寸高度相符且位移有限时，预检和执行临时保护两处范围。单视角、估高和自拟合结果不会自动增加障碍。Slide 已确认的位移同步写入图谱。

**v120 Bug 修复**　中心仍在原盒内时，符合条件的偏差也会参与沿程边界对照。复测没有结论时，最后有效的范围只供碰撞检查使用。自拟合数据不能生成独立障碍。

- **v10 基线** 从 RGB 分割和多视角几何定位物体。只有一个视角可用时可沿用此前多视角一致的高度。
- **v119 追加修复**　试移后的同名定位可补证。要求至少两个视角一致、本次位置及形状与受力物体相符，排除猜测高度、缺失和错对象。可靠结果自动刷新保护范围，后续矛盾撤销旧依据。[`test_two_view_masks_distinguish_stall_from_slide`](GCWM/tests/test_slide_motion.py)、[`test_predicted_box_never_replaces_current_slide_evidence`](GCWM/tests/test_slide_motion.py)、[`test_contradictory_remeasurement_revokes_previous_follow`](GCWM/tests/test_slide_motion.py)。
- **回归约束** 无深度图仍能定位，单视角不能覆盖更可信的高度。[`test_locate_measures_from_colour_images_when_there_is_no_depth`](GCWM/tests/test_robodojo_colour.py)、[`test_a_height_two_cameras_agreed_on_is_kept_for_when_one_sees_the_object`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-back_project"></a>

### `robo.back_project`

`robo.back_project(row: int, col: int, camera: str = 'cam_head') -> SeenPoint`

- **v10 基线** 把当前原图行列投到可见物体表面或桌面估计。
- **v113** 遮挡时不能用其他区域或被拒绝的几何结果虚构物体表面，桌面估计需明确标识。
- **回归约束** 不缓存被否决的物体几何。[`test_back_project_handles_occlusion`](GCWM/tests/test_robodojo_colour.py)、[`test_back_project_does_not_cache_rejected_geometry_as_object`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-project"></a>

### `robo.project`

`robo.project(xyz, camera='cam_head', *, step=-1) -> np.ndarray`

- **2026-12-23 · v127**　腕图投影按相机和实际记录帧复用位姿。保留单点和 N×3 输入，未完成记录的最新帧先刷新。见 [`test_pending_motion_never_uses_an_old_latest_alias`](GCWM/tests/test_recorded_view_runtime.py)。

- **2026-12-18 · Lite v125 Bug 修复**　同一状态、视角、相机参数和入参可复用投影数值。返回独立副本并重新登记投影来源。见 [`test_repeated_project_still_marks_provenance_and_misses_after_motion`](GCWM/tests/test_visual_reuse.py)。

- **2026-12-16 · v122**　记录当前局公开投影的相机与像素，识别原值和 float32 拷贝。仅跟踪明确回填，不按重投影误差猜测来源。见 [`test_projection_cannot_shrink_uncertainty_on_copy_or_retry`](GCWM/tests/test_projection_provenance.py)。

- **v10 基线** 单点或批量世界坐标按匹配端点投影为原图行列，屏外坐标不截断。
- **回归约束** 移腕前的世界点仍可按原步正确投影。[`test_geometry_batches_historical_wrists_and_rejects_weak_rays`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-intersect_plane"></a>

### `robo.intersect_plane`

`robo.intersect_plane(rc, z=None, camera='cam_head', *, step=-1, point=None, normal=None) -> np.ndarray`

- **2026-12-23 · Lite v127**　同相机、同帧、同平面多次单点投影可提示 N×2 批量计算。不同高度独立计算，历史腕图不更新当前状态。见 [`test_reuse_recorded_view_separates_arms_steps_and_height`](GCWM/tests/test_recorded_view_runtime.py)、[`test_no_batch_tip_for_mixed_views_heights_frames_or_vectorized_rows`](GCWM/tests/test_visual_batch_tip.py)。

**v127** Lite 在头图重复测量初始标点区域时，可在本轮工具回包附带 `outline_comparison`。标明参考帧和假设高度，不推断目标身份，不改投影返回或已执行动作。[`test_manual_plane_revisit_auto_compares_once_without_motion`](GCWM/tests/test_outline_registration.py)

- **2026-12-18 · Lite v125 Bug 修复**　重复求交按实际像素、平面、标定和视角复用。仅在整轮几何输入都来自更早轮次且未请求新图时提示复用，混合新旧标点时保留新计算。见 [`test_repeat_plane_preserves_shape_calibration_and_inputs`](GCWM/tests/test_visual_reuse.py)、[`test_geometry_reuse_feedback_keeps_work_and_skips_mixed_inputs`](GCWM/tests/test_visual_reuse.py)。

- **v10 基线** 将像素射线与指定高度或点、法向定义的平面求交，支持批量。平行或反向交点报错。
- **回归约束** 支持倾斜平面，拒绝相机后方的交点。[`test_geometry_batches_historical_wrists_and_rejects_weak_rays`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-triangulate"></a>

### `robo.triangulate`

`robo.triangulate(observations) -> dict`

- **2026-12-23 · Lite v127**　同组视角重复输入单点时可提示按对应顺序批量传点，保留标点次序和逐点结果。见 [`test_projection_and_paired_correspondence_tips_preserve_geometry`](GCWM/tests/test_visual_batch_tip.py)。

- **2026-12-22 · Lite v127**　区分像素重投影一致性和位置精度，提供逐点像素敏感度及局部误差估计。仅提取 `xyz` 时，按调用保留一次高敏感点提示。见 [`test_xyz_only_feedback_retains_pixel_sensitivity_one_cell`](GCWM/tests/test_fit_feedback.py)。

- **2026-12-22 · Lite v127 Bug 修复**　同一时刻、分布充分的独立边缘点可作为上沿高于登记值的证据。复制的投影、重复点和身份不明的重叠区域不用于高度对照。见 [`test_weak_or_ambiguous_points_are_not_an_object_boundary`](GCWM/tests/test_height_evidence.py)。

- **2026-12-19 · Lite v126 Bug 修复**　单手持物下同轮三角测量得到至少三个不同的一致点并包含当前帧时，工具回包可附一次 `fit_hint`。点的归属由主模型判断，纯历史、复制投影、双持及同轮已运动均不提示。见 [`test_fit_hint_only_once_for_lite_payload`](GCWM/tests/test_rigid_fit.py)、[`test_fit_marks_skip_unusable_contexts`](GCWM/tests/test_rigid_fit.py)。

- **2026-12-18 · Lite v125 Bug 修复**　复用完全相同观测的三角测量计算，每次重新核对像素来源。缓存不产生独立的接触证据。见 [`test_triangulation_recomputes_provenance_on_exact_hit`](GCWM/tests/test_visual_reuse.py)。

- **2026-12-16 · v122**　保留三角测量的数值。包含已知投影时标记来源及相机，避免把预测误读成新的视觉证明。见 [`test_projection_cannot_shrink_uncertainty_on_copy_or_retry`](GCWM/tests/test_projection_provenance.py)。

- **v10 基线** 同一静止点可跨相机、跨端点三角测量。最佳射线夹角至少 5° 且各视角重投影误差不超过 5 px 才判一致，低于 1° 拒绝求解。
- **回归约束** 相同视线不能构造深度。[`test_geometry_batches_historical_wrists_and_rejects_weak_rays`](GCWM/tests/test_robodojo_colour.py)。

<a id="robo-check_projection"></a>

### `robo.check_projection`

`robo.check_projection(xyz, camera='cam_head', *, step=-1, observed=None, overlay=False) -> dict`

- **2026-12-16 · v122**　公开像素与 `project` 共用来源核对。已有两路实测时，额外的预测视角不应冲掉实测。见 [`test_two_independent_views_survive_an_extra_predicted_view`](GCWM/tests/test_projection_provenance.py)。

- **v10 基线** 返回投影行列和入画状态，`observed` 给出像素误差，`overlay=True` 仅在有权读取的原图上叠加预测与实测点。
- **回归约束** 使用匹配端点计算误差，不能用新腕姿替换旧腕姿。[`test_geometry_batches_historical_wrists_and_rejects_weak_rays`](GCWM/tests/test_robodojo_colour.py)。

## 计划与验收

<a id="plan-set_goal"></a>

### `plan.set_goal`

`plan.set_goal(goal)`

- **2026-12-18 · Lite v125 提示**　补充更新整局目标的入口，保留原有里程碑。见 [`test_lite_plan_examples_reopen_only_disturbed_outcomes`](GCWM/tests/test_lite_api_examples.py)。

- **v0.9** 每局从空计划开始，登记整项任务的目标。验收准备步骤后仍须核对最终结果。
- **v107** 复核请求仅省略与任务指令逐字相同的目标，保留另行设定的目标。
- **回归约束** 新局不预置任务，独立目标必须送达复核。[`test_prompt_initializes_an_empty_plan_without_prescribing_a_task`](GCWM/tests/test_harness.py)、[`test_execution_review_preserves_a_distinct_goal_and_omits_empty_fields`](GCWM/tests/test_views.py)。

<a id="plan-add_milestone"></a>

### `plan.add_milestone`

`plan.add_milestone(name=None, *, target='', evidence='', status='pending', before=None, critical=True, refs=None)`

- **2026-12-15 · v121**　正式主计划要求非空 `refs` 列表。成员可以是已登记名称、别名、编号、`@left`、`@right` 或 `[主体, 关系描述, 客体]`。端点按身份解析，关系为非空文本，列表保序去重。缺失、未知或非法引用在写入前拒绝。重加同名前置项时，引用冲突必须用 `plan.revise` 处理。见 [`test_bound_milestones_resolve_refs_before_registration`](GCWM/tests/test_graph_harness.py)、[`test_bound_prerequisite_rejects_conflicting_refs`](GCWM/tests/test_graph_harness.py)。

- **v0.9** 允许多项同时 `active`。独立结果分开验收，同一结果可由双臂共享 ID。`before` 将前置项插入原目标之前。
- **v103** 按可观察结果拆分，顺序敏感的目标分开记录。仅在相同证据足以证明多个结果时合并。
- **v109** 新调用用 `target` 和 `evidence` 登记，自动分配 ID。兼容旧名称参数。`critical` 默认为真，须经独立验收，不能直接登记为已完成。
- **回归约束** 同一前置项重复登记不增加 ID，完成后恢复原目标。[`test_four_field_plan_keeps_ids_and_requires_approval`](GCWM/tests/test_harness.py)、[`test_insert_prerequisite_and_resume_original_outcome`](GCWM/tests/test_harness.py)。

<a id="plan-show"></a>

### `plan.show`

`plan.show(*, compact=False)`

- **2026-12-18 · Lite v125 提示**　补充查看计划、读取 next_id 和简表的入口。见 [`test_lite_plan_examples_reopen_only_disturbed_outcomes`](GCWM/tests/test_lite_api_examples.py)。

- **2026-12-15 · v121**　主计划的精简列表增加 `refs`，与无名称参数的登记结果一致。未绑定场景且无引用的旧计划仍返回四个字段。见 [`test_bound_milestones_resolve_refs_before_registration`](GCWM/tests/test_graph_harness.py)、[`test_unbinding_restores_the_legacy_summary`](GCWM/tests/test_graph_harness.py)。

- **v109** `compact=True` 只列 `id`、`target`、`evidence`、`status`。无参数仍返回完整计划，保留验收记录、备注和当前项。
- **回归约束** 插入前置项、修订目标均不得改变旧 ID。[`test_four_field_plan_keeps_ids_and_requires_approval`](GCWM/tests/test_harness.py)。

<a id="plan-set_next"></a>

### `plan.set_next`

`plan.set_next(name)`

- **2026-12-20 · Lite v126 · 决策反馈**　主动延期已报告失败的目标时显示返回条件。普通切换、已完成和更换对象的目标不据此触发提醒。见 [`test_resolved_or_rebound_goal_retires_the_reminder`](GCWM/tests/test_lite_deferred_goals.py)。

- **2026-12-16 · v122**　暂缓未完成目标时简述遗留证据。返回同一目标时检查原物体引用、运动和几何变化，过期建议不再作为当前约束。见 [`test_search_diagnosis_is_scoped_and_only_advisory`](GCWM/tests/test_strategy_memory.py)。

- **v0.9** 选中的未完成项用于后续动作，`pending` 转为 `active`。
- **v109** 已完成项须先显式重开。同一段 Python 内切换目标不得改写已下发动作的绑定。
- **v114 修复 · 2026-12-13** 发生滑移时核对受影响手的动作或闭爪绑定。另一臂当前选中的里程碑不能接收这条失败记忆。
- **回归约束** 按下发时的 ID 记录，复核时切换目标不影响归属。[`test_motion_uses_current_id_at_dispatch_and_skips_readonly_calls`](GCWM/tests/test_auto_action_checks.py)、[`test_action_binding_survives_plan_switch_and_ignores_later_motion`](GCWM/tests/test_review_owner.py)。 [`test_passive_hand_change_binds_review_and_memory_to_closure`](GCWM/tests/test_review_owner.py)。

<a id="plan-revise"></a>

### `plan.revise`

`plan.revise(milestone, *, reason, name=None, target=None, evidence=None, refs=None)`

- **2026-12-18 · Lite v125 提示**　示例按编号传入修订原因及变更字段，保留原目标编号。见 [`test_lite_plan_examples_reopen_only_disturbed_outcomes`](GCWM/tests/test_lite_api_examples.py)。

- **2026-12-15 · v121**　省略 `refs` 保留原引用。更换对象或关系会清除旧验收，已完成项按原编号重新激活。换用解析结果相同的别名不改变状态，未知对象不会改写计划。见 [`test_revising_refs_reopens_and_replaces_approval`](GCWM/tests/test_graph_harness.py)、[`test_plan_writes_sync_verification_and_rollback`](GCWM/tests/test_graph_harness.py)。

- **v0.9** 按原 ID 修订并记录原因及修改前后的字段。目标或验收条件变化会清除旧裁决，只改标签保留原验收。
- **v109** 原已完成项修订后重开时，即使另有下一项也将该项设为当前项。
- **回归约束** 不得复用另一套目标或证据条件的批准。[`test_revise_keeps_id_and_requires_fresh_evidence_for_changed_target`](GCWM/tests/test_harness.py)、[`test_an_explicitly_reopened_outcome_becomes_current`](GCWM/tests/test_harness.py)。

<a id="plan-recheck"></a>

### `plan.recheck`

`plan.recheck(ids, *, reason)`

- **2026-12-18 · Lite v125 提示**　补充按编号重新打开可能受扰的成果，保留未受影响的目标。见 [`test_lite_plan_examples_reopen_only_disturbed_outcomes`](GCWM/tests/test_lite_api_examples.py)。

- **v106** 支撑或部件受扰时只重开指定结果，记录原因、保留历史并撤销旧批准。重新验收前阻止成功收尾。
- **v109** 纠偏动作归给首个重开的 ID，即使原先已经自动选到了下一项。
- **回归约束** 其他目标保持原状，复验不能丢失动作归属。[`test_disturbance_reopens_only_affected_outcomes_until_rechecked`](GCWM/tests/test_harness.py)、[`test_correction_uses_first_reopened_id_instead_of_next_pending_outcome`](GCWM/tests/test_auto_action_checks.py)。

<a id="plan-mark"></a>

### `plan.mark`

`plan.mark(name, status, *, note='')`

- **2026-12-22 · Lite v126**　标为受阻时记录目标和原因，允许同一段 Python 接着执行纠偏。见 [`test_lite_runtime_keeps_the_actual_report_when_actor_changes_goal`](GCWM/tests/test_lite_deferred_goals.py)。

- **2026-12-20 · Lite v126 · 决策反馈**　保留当前目标显式失败的原因。相关手释放、收到新目标位置或后继里程碑完成时按条件提醒一次，不替换当前选择。见 [`test_revisit_once_on_relevant_release_no_new_permission_or_selection`](GCWM/tests/test_lite_deferred_goals.py)。

**2026-12-19 · Lite v126**　一次掉件后同时报告多个受阻目标时，反馈区分实际掉件物体和缺少匹配证据的目标。保留调用者的状态决定，不要求重抓。见 [`test_actor_blocked_marks_keep_control_and_separate_measured_loss`](GCWM/tests/test_lite_grasp_scope.py)。

- **2026-12-18 · Lite v125 提示**　说明 blocked 和 failed 记录问题后仍保持活动状态。见 [`test_lite_plan_examples_reopen_only_disturbed_outcomes`](GCWM/tests/test_lite_api_examples.py)。

- **2026-12-17 · Lite v125 精简校验**　显式完成声明与 `verify.check` 共用间距警告，缺测不会自动产生定量结论。见 [`test_lite_unmeasured_spacing_keeps_actor_claim_and_reports_uncertainty`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · v125**　Lite 关键目标的 `completed` 与 `verify.check` 共用间距证据检查。缺证据时目标保持活动，返回当前应测的条件。见 [`test_lite_unmeasured_spacing_keeps_actor_claim_and_reports_uncertainty`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · Lite**　由主模型确认完成，显式重开会撤销该确认。见 [`test_lite_claims_update_graph_and_recheck_still_blocks_finish`](GCWM/tests/test_lite_review.py)。

- **2026-12-14 · v117 Bug 修复** 完成关键项仍与 `verify.check` 共用裁决。当前手在搬运中更换里程碑时，连续 KEEP 动作可追溯到上一项的抓持。另一手执行独立任务时不影响当前项。[`test_release_review_follows_continuous_carry_across_milestones`](GCWM/tests/test_release_review.py)、[`test_release_review_ignores_other_tasks_hand_during_carry`](GCWM/tests/test_release_review.py)。

- **2026-12-14 · v117** 与 `verify.check` 共用当前测量及释放校验。以备注申请完成不能跳过关键项的距离验收。辅助项沿用原语义。[`test_distance_review_controls_milestone_completion`](GCWM/tests/test_distance_runtime.py)。

- **2026-12-14 · v116** 完成时与 `verify.check` 同用独立验收。通过后可跟踪必须持续保持的手部终态。历史步骤不受影响。[`test_last_accepted_outcome_can_reopen_without_active_owner`](GCWM/tests/test_maintained_outcomes.py)。

- **v0.9** 兼容旧脚本的状态变更入口。关键项标记完成同样需要审核批准，非关键辅助项可直接完成。已批准结果不重复审核，修改验收条件后须重新申请。
- **v109** 显式重开已完成项时将其设为当前项，保证后续纠偏动作归属正确。
- **回归约束** 无审核、审核异常或未获批准时，关键项不能通过。[`test_critical_milestone_paths_fail_closed_and_revisions_need_review`](GCWM/tests/test_harness.py)。

<a id="verify-check"></a>

### `verify.check`

`verify.check(milestone, *, ok, evidence, panels=None, observation='', checks=None)`

- **2026-12-23 · Lite v127**　主模型自报目标未达成时，单一匹配的抓持尝试可随本轮反馈返回。没有身份依据时保留手臂与里程碑归属，双手有歧义时不强行指派。验收结果和运动权限不变。见 [`test_actor_failure_receives_a_trial_but_no_new_restriction`](GCWM/tests/test_recovery_memory.py)。

- **2026-12-22 · Lite v126**　保留自验失败和未完成状态，取消自验失败触发的动作暂停。见 [`test_lite_runtime_keeps_the_actual_report_when_actor_changes_goal`](GCWM/tests/test_lite_deferred_goals.py)。

- **2026-12-20 · Lite v126 · 决策反馈**　负验收与主动切换使用相同的延期机制。未选中的目标和历史负验收不触发新提醒，不改变验收标准。见 [`test_negative_report_for_secondary_goal_does_not_invent_a_switch`](GCWM/tests/test_lite_deferred_goals.py)。

- **2026-12-19 · Lite v126**　动态完成卡片标出自报、缺少实测、数值触边或数值达标。里程碑简写时可从任务中关联单一明确的间距用于提示。自报仍可通过，原有验收与执行条件不变。见 [`test_lite_next_request_marks_unmeasured_actor_claim_without_rejecting_it`](GCWM/tests/test_completion_memory.py)、[`test_measured_and_borderline_claims_are_not_equally_supported`](GCWM/tests/test_completion_memory.py)。

- **2026-12-19 · Lite v126**　轮廓建议透传几何对照和可选的观察腕预检结果，不改变 `accepted`、接触授权或碰撞保护。见 [`test_circle_requires_visible_rim_and_proxies_do_not_authorize_spacing`](GCWM/tests/test_outline_vision.py)、[`test_observer_keeps_collision_guard_without_pause`](GCWM/tests/test_outline_observer.py)。

- **2026-12-19 · Lite v126 Bug 修复**　对指明物体和目标区域的包含关系，`outline_advice` 优先复用当前唯一的轮廓测量。已有区域内界时也可按登记范围寻找当前 RGB 中的完整轮廓，同时返回 `containment_margin_mm`、`center_margin_mm` 和 `error_mm`。不从容器外框或碰撞余量推断内界。轮廓缺失或视角冲突时仅提示不确定，验收与执行条件不变。见 [`test_automatic_contour_fit_uses_actual_rgb_not_the_padded_proxy`](GCWM/tests/test_outline_regions.py)、[`test_outer_proxies_are_not_inner_regions`](GCWM/tests/test_outline_regions.py)、[`test_distinct_subject_hypotheses_with_one_region_do_not_pick_a_winner`](GCWM/tests/test_outline_regions.py)。

- **2026-12-19 · Lite v126**　自报完成时可返回 `outline_advice`，用当前可见圆形外沿提示临界间距或建议按内边界复核包含关系。保持验收结论和调用次数不变。见 [`test_lite_containment_notice_preserves_actor_decision_and_request_count`](GCWM/tests/test_outline_vision.py)、[`test_circle_requires_visible_rim_and_proxies_do_not_authorize_spacing`](GCWM/tests/test_outline_vision.py)。

- **2026-12-19 · Lite v126 Bug 修复**　失败自验只触发关联抓持的复查。核对图像端点、目标、抓持周期、开度异常、清载和同一物体保护盒与手指扫掠范围的分离，单凭文字不撤销载荷。验收仍报告失败。见 [`test_rejected_milestone_does_not_discard_unresolved_load`](GCWM/tests/test_lite_cleared_loss.py)。

- **2026-12-18 · Lite v125 提示**　为避免误用候选行的 `evidence_id`，明确选定当前点对后用 `approach_gap` 取得 `measurement_id`，横向字段放入单条检查字典。验收计算不变。见 [`test_citing_unusable_evidence_does_not_make_it_a_measurement`](GCWM/tests/test_lite_numeric_checks.py)。

- **2026-12-18 · Lite v125**　只有首次提交关键目标完成且通过本地检查时才考虑独立复核。明确反证退回当前完成声明，证据不足保留自验并返回 `advisory`、`reason` 与 `next_check`，请求异常也不新增运动限制。见 [`test_advisory_and_full_reason_reach_verify_result_in_current_python_cell`](GCWM/tests/test_lite_milestone_review.py)、[`test_independent_advice_never_upgrades_a_failed_host_condition`](GCWM/tests/test_lite_milestone_review.py)。

- **2026-12-17 · Lite v125**　可选 `checks=[dict(measurement_id=g["measurement_id"],min_m=lo,max_m=hi)]` 从当前目标、当前端点的原始测量取数。默认 `gap_m`，只传上界时检查绝对值，横向偏移用 `field="lateral_offset_m"`。有效误差区间明确越界则未达标，触边仅提示。主动引用计划、过期或矛盾证据返回不足。普通主模型自评继续可用，无新增运动限制或模型请求。见 [`test_real_harness_cannot_override_a_miss_by_editing_the_value_or_retrying`](GCWM/tests/test_lite_numeric_checks.py)、[`test_cited_pair_survives_compression_but_not_conflicting_evidence_or_motion`](GCWM/tests/test_lite_numeric_checks.py)、[`test_one_pair_can_check_both_axial_and_lateral_offsets`](GCWM/tests/test_lite_numeric_checks.py)。

- **2026-12-17 · Lite v125 精简校验**　间距缺测、低精度或触边时保留自验及警告。可靠测量区间完全越界、仍持相关载荷或明确报告失败时拒绝完成。见 [`test_lite_reliable_gap_disjoint_from_requirement_still_blocks`](GCWM/tests/test_lite_placement.py)、[`test_lite_measurement_reuses_only_the_host_result`](GCWM/tests/test_lite_placement.py)。

- **2026-12-17 · v125 修复**　只有本次完成才返回 `accepted=True`。证据不足、失败、失效、重复确认均为 False。Lite 自验拒绝时在顶层列出原因，保留 `acceptance.next_check` 和原三态 `ok`。独立验收仍只返回一份详情。示例根据结果决定后续动作，允许主动重排。见 [`test_live_verify_branch_uses_returned_acceptance`](GCWM/tests/test_v125_decision_contract.py)、[`test_local_and_lost_result_never_authorize_goal_advance`](GCWM/tests/test_v125_decision_contract.py)。

- **2026-12-16 · v125**　Lite 普通目标仍由主模型自验。明确数值间距目标需要当前目标、当前动作端点的有效双视角间距。依次使用最近的独立标记对，误差区间必须在边界内。支撑、朝向与标点身份仍需主模型判断。见 [`test_lite_spacing_needs_a_current_in_bounds_pair`](GCWM/tests/test_lite_placement.py)。

- **2026-12-16 · Lite**　以主模型主动提交的结果为准，自评记为 policy_self_check。原版保留独立验收。见 [`test_lite_claims_update_graph_and_recheck_still_blocks_finish`](GCWM/tests/test_lite_review.py)。

- **2026-12-16 · v122**　审核侧同步识别投影回填。预测结果不能单独通过验收，也不会否定独立有效观测。见 [`test_reviewer_projection_cannot_verify_or_invalidate_a_distance`](GCWM/tests/test_projection_provenance.py)。

**2026-12-15 · v120**　明确要求某一面朝向且里程碑有扰动记录时，审核需引用当前实际收到的视图和可辨特征。普通落位沿用原流程。

**v120 Bug 修复**　扰动保留原里程碑和实体归属。后续操作同一实体时继承风险，静止的另一手不牵连当前任务。无法分辨、仅描述平面轮廓和轴向的证据不通过。仍需视觉模型判断表面特征是否真实。见 [`test_planar_or_uncertain_evidence_cannot_establish_exposed_face`](GCWM/tests/test_pose_review.py)、[`test_pose_risk_follows_grasped_entity_not_stationary_arm_or_similar_label`](GCWM/tests/test_scene_memory.py)、[`test_grip_loss_risk_survives_unprotect_and_regrasp`](GCWM/tests/test_scene_memory.py)。

- **2026-12-14 · v117 Bug 修复** 释放前取证不再取消最终释放要求。明确要求全开的手按实测开度核对，沿用 0.97 阈值，无须审核器主动填写 `maintain`。只要求脱离的普通放置仍允许部分张开后撤离。[`test_release_review_keeps_target_separate_from_before_release_evidence`](GCWM/tests/test_release_review.py)、[`test_release_review_checks_live_full_open_without_maintain`](GCWM/tests/test_release_review.py)。
- **距离与偏移** 完整读取否定比较和双边不等式，明确并列的多个距离分别要求来源。反转两点和测量轴仍属同一证据。若成功拟合且唯一未决项是符号，只能据完整误差区间确认绝对偏移容差，不能用来建议方向。[`test_distance_comparisons_keep_the_intended_bounds`](GCWM/tests/test_distance_review.py)、[`test_parallel_outcomes_need_independent_edges_even_when_axis_is_reversed`](GCWM/tests/test_distance_review.py)、[`test_uncertain_sign_only_supports_a_confirmed_absolute_offset`](GCWM/tests/test_distance_review.py)。

- **2026-12-14 · v117** 只有当前端点的测量误差区间严格落在识别出的距离限制内才允许批准。缺引用、触界或同项测量矛盾均需补测。独立轴的未知结果不覆盖有效间距，普通放置保留当前图像验收。[`test_unsupported_approval_is_held_for_fresh_measurement`](GCWM/tests/test_distance_review.py)、[`test_one_inconclusive_axis_does_not_discard_an_independent_valid_gap`](GCWM/tests/test_distance_review.py)。
- **释放复核** 按动作归属检查仍持物或未完成张开的证据。另一只手持有其他物体、已局部松开并撤离的情况不会仅因未全开被拒。[`test_release_review_uses_measured_endpoint_after_delayed_open`](GCWM/tests/test_release_review.py)、[`test_release_review_accepts_partial_open_after_withdrawal`](GCWM/tests/test_release_review.py)。

- **2026-12-14 · v116** 审核可用 `maintain` 标记必须保持的单手或双手全开、归位条件。实测矛盾不能通过，后续失效重开对应 ID。未标注的物品变化仍需 `plan.recheck`。[`test_approval_cannot_override_contradictory_measured_opening`](GCWM/tests/test_maintained_outcomes.py)。

- **v10–v106** 变化或交接看前后帧，顺序和计数看过程帧。精细入座逐处检查深度、姿态、支撑及释放后稳定性。v104 起审核可在时限内只读查图和测量，最多两轮，每轮四项。
- **v103** 同状态、同目标下重复提交被拒证据可复用裁决。补图、补测、实物或目标变化允许重审，审核返回无效允许重试。
- **v109** `ok=True` 申请验收，`ok=False` 报告未达成或结果丢失。读取 `plan_status` 判断是否完成。缺证或已完成时 `ok` 可为 `None`。已完成项不重复送审。
- **v110–v112** 精细操作的测量、独立标点、逐对接触及多点松爪检查逐步加强，执行检查本身不批准里程碑。
- **v113** 明确要求张爪时要复核最终开度。可用 `panels` 附 1–6 张已展示画面，指定画面缺失时不能验收。
- **回归约束** 审核只读，旧批准不得配给新声明或新图。[`test_milestone_review_is_read_only_and_metered`](GCWM/tests/test_views.py)、[`test_completed_check_does_not_pair_a_new_claim_with_an_old_approval`](GCWM/tests/test_harness.py)。

<a id="verify-check_result"></a>

### `verify.check_result`

`verify.check_result(milestone, result, *, arm=None, observation='')`

- **2026-12-18 · Lite v125 提示**　补充按手登记动作结果的入口，动作记录不批准里程碑。见 [`test_lite_plan_examples_reopen_only_disturbed_outcomes`](GCWM/tests/test_lite_api_examples.py)。

- **v0.9** 按手检查动作返回，双臂独立结果须区分手，共同结果可用 `both`。预检、未执行、到位和实际达成分别记录。
- **v109** 框架自动检查，旧脚本手动检查同一返回对象可复用结果。夹爪闭合、交接或插入行程结束仍需观察。
- **v114 修复 · 2026-12-13** 自动动作检查仍按实际执行手记录。夹持异常单独定位受影响手，动作失败与另一手滑移同时出现时保留原暂停原因。
- **回归约束** 同一动作不重复计数，动作成功不能代替验收。[`test_mapping_is_per_action_and_legacy_checks_do_not_double_count`](GCWM/tests/test_auto_action_checks.py)、[`test_transfer_and_insertion_require_observation_even_after_motion`](GCWM/tests/test_auto_action_checks.py)。 [`test_simultaneous_motion_failure_and_opposite_slip_preserve_pause_but_no_owner`](GCWM/tests/test_review_owner.py)。

<a id="verify-recent"></a>

### `verify.recent`

`verify.recent(n=5)`

- **2026-12-18 · Lite v125 提示**　补充读取最近 n 条记录，说明其中可能包含动作结果。见 [`test_lite_plan_examples_reopen_only_disturbed_outcomes`](GCWM/tests/test_lite_api_examples.py)。

- **v0.9** 从本局 `harness/verify.jsonl` 读取最近检查，默认五项。
- **v109** 包含自动动作检查。重开和重复申请已完成结果均不改写旧证据。
- **回归约束** 复验前后保留历史，重复完成不追加虚假记录。[`test_disturbance_reopens_only_affected_outcomes_until_rechecked`](GCWM/tests/test_harness.py)、[`test_completed_check_does_not_pair_a_new_claim_with_an_old_approval`](GCWM/tests/test_harness.py)。

## 工具调用

<a id="python"></a>

### `python`

`python(code: string, image_return?: all|final|none)`

- **2026-12-23 · Lite v127**　以往压缩后经常要逐轮找函数和回包。现在原切点按近期引用补全短函数源码，`recall(3, 7)` 按原调用配对代码与反馈，`recall(match='O1')` 检索已归档记录，`full=True` 读取完整数据。大范围打印优先显示异常和开度。原文件可直接读取，用户同名变量优先。见 [`test_recall_is_live_across_cuts_and_prefix_unchanged_between`](GCWM/tests/test_lite_working_memory.py)、[`test_broad_printed_index_does_not_drop_middle_rounds_or_hide_python_results`](GCWM/tests/test_lite_working_memory.py)。

- **2026-12-23 · Lite v127**　入口、循环及推导式检查已有终止信号，正常计算不设迭代次数上限。批量计算提示按方法每局最多一次，保留原始源码回查。见 [`test_compute_only_loops_cancel_and_live_helpers_survive_across_cells`](GCWM/tests/test_recorded_view_runtime.py)、[`test_batch_tip_works_on_cached_points_and_is_not_repeated`](GCWM/tests/test_visual_batch_tip.py)。

- **2026-12-22 · Lite v126**　同次拦截的原因只显示一次，标明手臂、碰撞部位及障碍名或不可达原因。确定零步时收起重复坐标，保留已执行部分的终点、其它异常和 Python 原始对象。见 [`test_lite_zero_step_stop_shows_only_cause_and_preserves_partial_endpoint`](GCWM/tests/test_lite_display.py)。

- **2026-12-21 · v126**　默认回包省略没有实测值的推拉与试提占位信息。保留原始 Python 返回、轨迹数、恢复提示和实际异常。见 [`test_empty_tracks_do_not_hide_other_evidence_or_interrupted_motion`](GCWM/tests/test_lite_decision_feedback.py)。
- **2026-12-21 · Lite v126**　输入缺失、非字符串、空白分别提示 `python_input_error`，不创建虚假单元，赋值等无输出操作仍然生效。重复源码仅引用同窗口可见的完整内容。长历史回查只在成功交付且位于请求末尾时索引可还原代码，重试、混合结果、归档原文和其他已缓存消息不变。见 [回查和输入测试](GCWM/tests/test_lite_recall_display.py)。

- **2026-12-20 · Lite v126 · 决策反馈**　已归档的长历史回查按轮次识别代码及结果，列出相邻暂停与后续动作到位的出处。原记录仍可查询，历史像素和接触授权不复用。见 [`test_retry_pointers_preserve_method_without_asserting_support`](GCWM/tests/test_lite_history.py)。

- **2026-12-20 · Lite v126 · 回包消歧**　模型回包把操作风险、停顿和专门建议放在普通输出之前。打印过的完整换手提示只显示一次。超长的编号历史按记录缩短，保留中间的短单元，沿用原字符预算。见 [`test_keep_short_numbered_history_in_middle`](GCWM/tests/test_lite_decision_feedback.py)。

- **2026-12-20 · Lite v126**　撤手后按抓持周期和目标引用复用当次头图，`placement_check` 区分轴向间距、最近边缘距离与误差。遮挡时最多复用下一个端点，提示不写入验收。长回包优先保留动作异常和操作建议。见 [`test_outgoing_rgb_gap_check_is_advisory_and_scope_follows_object`](GCWM/tests/test_placement_feedback.py)、[`test_retry_only_next_endpoint_after_occlusion`](GCWM/tests/test_placement_feedback.py)、[`test_skip_stale_unrelated_or_ambiguous_gap_checks`](GCWM/tests/test_placement_feedback.py)、[`test_long_wire_output_keeps_action_checks_and_complete_handoff`](GCWM/tests/test_relay_preview.py)。

- **2026-12-20 · Lite v126**　首次试提有可靠远端滞后时附 `lift_observation`，同轮后续动作不抹去该观测。预检的 `handoff_hint`、`pace_option` 可随 Lite 工具回包送达，无需显式打印。见 [`test_timing_and_exchange_visible_in_pure_feedback`](GCWM/tests/test_motion_pace.py)。

- **2026-12-18 · Lite v125 历史回查**　压缩后显示存活的自写函数签名、定义单元以及直接调用或构造字段，优先展示近期使用的函数。索引不求值，不导入旧代码。Lite 为 `inspect_views`、`approach_gap`、`held_tip`、`contact_check`、`insert` 和 `preview_transport` 补充用法，签名和执行判断不变。见 [`test_live_hints_follow_source_and_aliases`](GCWM/tests/test_lite_helpers.py)、[`test_compaction_prefers_used_helpers_within_byte_budget`](GCWM/tests/test_lite_helpers.py)、[`test_lite_api_examples_match_live_signatures`](GCWM/tests/test_lite_api_examples.py)、[`test_lite_api_examples_use_live_results`](GCWM/tests/test_lite_api_examples.py)、[`test_lite_transport_example_checks_release_and_retreat`](GCWM/tests/test_lite_api_examples.py)。

- **2026-12-17 · Lite v125 精简校验**　原先动态定义的函数无法通过 `inspect.getsource` 找回。执行时临时提供本局各轮的函数源码，结束后移除进程级缓存。保留沙箱检查、工作区索引和原错误行号。见 [`test_inspect_same_cell_and_saved_redefined_helper`](GCWM/tests/test_lite_cell_source.py)、[`test_source_lookup_preserves_guardrails_and_full_mode`](GCWM/tests/test_lite_cell_source.py)。

- **2026-12-17 · Lite v125 专用可选参数**　Lite 在上述工具参数中增加 `strategy_memory?: string`，与 `code` 一同提交，由运行时接收，执行器只收到原有参数。主模型首次规划或换方案时写入一份简短记录。建议两三句，提示上限 800 tokens，程序按 3,200 字符限制写入，摘要展示另受 3,200 字节限制。省略、空白、类型不符、超长、空代码、回包异常或跳过调用均保留上一份。调用原文随本局归档，常规版签名不变。见 [`test_lite_strategy_uses_only_existing_python_calls_and_preserves_cached_prefix`](GCWM/tests/test_openai_runtime.py)。

- **2026-12-17 · v125 分阶段归档**　早期 Python 调用和回包改存当局工作区 `history_R*.json`，按助手轮号取回。摘要附当前可用名称、函数签名和来源文件，保留原解释器。索引不调用用户函数或输出变量值。见 [`test_index_never_formats_values_or_runs_hooks`](GCWM/tests/test_lite_workspace.py)、[`test_lite_batches_old_output_without_losing_python_or_replay`](GCWM/tests/test_openai_runtime.py)。

- **2026-12-17 · v125 精简与修复**　Lite 保留代码、变量和工具调用配对。旧轮次冗长的控制台输出按批次精简，短输出、验收返回和结构化失败记录保留。原始结果仍可在日志中回查。见 [`test_lite_batches_old_output_without_losing_python_or_replay`](GCWM/tests/test_openai_runtime.py)。

**2026-12-15 · v120**　按需返回 `scene_memory` 摘要。可在 `motion.grasp_alerts` 查看对应手、信号类型和动作内步号。

- **v119 追加修复**　同一轮滑动后再执行等待等其他动作，精简回包用 `motion.previous_slide` 保留最近一次滑动的步号和观察结果。等待的碰撞检查保持有效。[`test_wait_preserves_slide_feedback`](GCWM/tests/test_slide_motion.py)。

- **2026-12-14 · v118 Bug 修复** 动态回包可包含 `withdrawal_recommendation` 的建议、调用和执行后检查，或 `contact_guide` 的说明与独立提示图。只使用已送达的当前端点相机，按投影范围、局部对比度与间距选一张。提示图不授予原图访问权，不作为接触证据。同帧同手同区域仅在实际送达后去重。[`test_printed_recommendation_uses_only_live_unmodified_bindings`](GCWM/tests/test_exit_search.py)、[`test_unprinted_recommendation_runs_only_when_explicitly_called`](GCWM/tests/test_exit_search.py)、[`test_wrong_mark_gets_one_delivered_guide_without_authorizing_contact`](GCWM/tests/test_contact_guide.py)、[`test_guide_requires_delivered_in_frame_distinct_features`](GCWM/tests/test_contact_guide.py)、[`test_guide_prefers_edges_over_blank_magnified_projection`](GCWM/tests/test_contact_guide.py)。

- **v0.9–v103** 同局复用 Python 状态，一次收集独立观察。仅依赖数值且条件不变时可连续动作。需要解释新图、动作受阻或异常时暂停。
- **v107** 合并同帧计算。一次调用内路径预检共用路线数、耗时与重复碰撞额度，触发停止后同一回复中的后续工具等待新决策。
- **v109** 起点和目标未变且证据齐全时可在预检后继续执行。相同暂停原因只反馈一次。
- **v113–v114** 规划时按顺序比较候选，首次抓取前可比较原位与移动后布局，提前安排放置、松爪及观察。布局预检计入共享额度，不能作为动作证据。
- **回归约束** 受阻后不执行同批后续松爪，布局查询不能绕过预算。[`test_batched_motion_stops_before_release_and_resumes_after_review`](GCWM/tests/test_views.py)、[`test_layout_budget_is_shared_with_normal_previews`](GCWM/tests/test_preview_layouts.py)。

<a id="finish"></a>

### `finish`

`finish(status: success, summary: string)`

- **2026-12-22 · Lite v126**　最终保持期间若出现新的疑似掉件，返回中断原因和实际端点，保留下一轮决策机会，不写入成功。见 [`test_lite_drop_interrupts_once_and_returns_control`](GCWM/tests/test_lite_retention.py)。

- **2026-12-19 · Lite v126 Bug 修复**　最终保持与显式等待共用逐步检查。已释放的空手出现微小反馈偏差时，在原保持位置的碰撞采样精度内保持当前关节，避免反向追踪旧目标。保留原终态复查。见 [`test_wait_resamples_only_stationary_released_hand`](GCWM/tests/test_lite_settle.py)。

- **2026-12-16 · v123 Bug 修复**　兼容的 failure、stuck 与 give_up 一样，Lite 归位受阻时返回 blocked，不写入放弃或成功。见 [`test_lite_give_up_still_requires_safe_home`](GCWM/tests/test_lite_review.py)。

- **2026-12-16 · Lite**　检查必需目标的自评状态及最终保持。主动重开的目标需要主模型再次确认。见 [`test_lite_claims_update_graph_and_recheck_still_blocks_finish`](GCWM/tests/test_lite_review.py)。

- **2026-12-14 · v116** 保持结束后再次核对终态。若等待时条件失效，返回 `pending_milestones` 与 `final_hold`，不记录成功。保持原有环境终止处理。[`test_finish_rechecks_opening_after_physics_settles`](GCWM/tests/test_maintained_outcomes.py)。

- **v0.9** 成功结束前须有关键任务结果，关键项由宿主核对批准记录。仅登记辅助项不足以成功收尾。
- **v104** 通过后保持当前双臂姿态及夹爪指令最多 10 个仿真步，环境结束或预算耗尽时提前停止，不再请求模型。
- **v106–v109** 受扰项须重新验收，宿主记录的批准须与当前目标和验收条件相符。
- **回归约束** 缺证不得成功，稳定等待仅在验收通过后执行。[`test_key_milestone_requests_evidence_before_finish`](GCWM/tests/test_views.py)、[`test_batched_motion_stops_before_release_and_resumes_after_review`](GCWM/tests/test_views.py)。

<a id="give_up"></a>

### `give_up`

`give_up(reason: string, avoid?: array)`

- **2026-12-18 · Lite v125 提示**　原描述容易引发放弃前重复归位。固定手册和顶层工具定义同步说明有效放弃请求会尝试一次双臂安全归位，受阻处理不变。见 [`test_lite_give_up_still_requires_safe_home`](GCWM/tests/test_lite_review.py)。

- **2026-12-16 · v123 Bug 修复**　取代早期 Lite 归位失败后继续请求模型的处理。有效请求只尝试一次安全归位。归位受阻或未到位以 blocked 停止，保留放弃原因与归位反馈，finish 留空。只有实测双臂到位才记录 abandoned。完整版的审批未变。见 [`test_lite_give_up_still_requires_safe_home`](GCWM/tests/test_lite_review.py)。

- **2026-12-16 · Lite**　主模型说明原因后直接进入归位，路径受阻时返回执行反馈。见 [`test_lite_give_up_still_requires_safe_home`](GCWM/tests/test_lite_review.py)。

- **2026-12-16 · v122 迭代 9**　原审批拒绝后，相同证据反复要求无人值守环境等待人工清障。现在仅在明确重复请求、双手已张开且无载荷或支撑记录、双臂归位预检在起点即与登记对象碰撞、图像和决策证据不变时，改请独立审核员判断能否静止结束失败。只有单独的 `stop_in_place=true` 才记录 `blocked`。不执行动作，不写入成功或已归位放弃。改变视图、目标、路径预检、物理状态或场景后重新走原审批。见 [`test_repeated_stop_requires_independent_stationary_verdict`](GCWM/tests/test_views.py)、[`test_stationary_review_requires_current_start_collision_and_unladen_arms`](GCWM/tests/test_views.py)。

- **v0.9–v103** 提交实际阻碍和已尝试方案，独立审核批准后才允许双臂回零。仅实测双臂到位且未受阻、未截断时结束。旧 `finish` 的 `stuck`、`failure` 同样走审批。
- **v107–v108** 审核可查看最新预检，即使尚未执行新的运动。预检不能替代回零结果。
- **回归约束** 审核不可用、拒绝或回零失败均不得标为已放弃。[`test_give_up_requires_independent_approval_and_measured_home`](GCWM/tests/test_views.py)、[`test_give_up_sees_new_previews_even_without_another_motion`](GCWM/tests/test_views.py)。
