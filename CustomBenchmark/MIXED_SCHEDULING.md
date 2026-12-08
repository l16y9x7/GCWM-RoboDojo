# 同 GPU 混合调度

**状态：已于 2026-12-08 20:33（北京时间）部署到 211 / 63，线上路由模式为 `mixed`。**
211 已确认节点在线、16 个唯一工位均支持两类 benchmark、四卡显存采样稳定。
本次未启动策略任务；真实双 benchmark 同卡运行、显存峰值及故障恢复仍需实机执行验收。
此前整卡交接模式的发布记录见 [SHARED_SCHEDULING.md](SHARED_SCHEDULING.md)。

## 三种模式

| 配置 | 资源使用方式 |
| --- | --- |
| `fixed` | 原有固定 GPU 路由。 |
| `shared` | 同一 GPU 在 RoboDojo 与 custom10 之间整卡交接；确认原后端释放后才开放另一后端。 |
| `mixed` | 同一 GPU 的不同全局工位可以分别运行 RoboDojo 与 custom10；总工位数仍为控制台配置的 N。 |

三种模式沿用一个 `sim_node`、同一个节点 ID 和已有物理 GPU 资源池。
`mixed` 不新增第二套 GPU 配额，不把 N 个工位变成 2N，也不把 CustomBenchmark
改成常驻仿真世界。RoboDojo 继续使用 resident worker；custom10 继续每次执行启动
自己的容器、SimulationApp、策略会话和输出目录。

## 全局工位与执行隔离

两个后端都可以知道同一 GPU 的 N 个工位，但只有 router 对外分配它们。
例如 GPU 0 容量为 3 时，`ws-01` 可以运行 RoboDojo、`ws-02` 运行 custom10，
`ws-03` 空闲。router 对 node 仍只返回这 3 个工位和一个稳定的 logical process ID。
node 采样并上报这张物理 GPU 的总显存，不能分别给两个后端计算一份空闲显存。

`mixed_leases` 在发送 start 前持久化 execution、后端、工位、完整命令及状态，
数据库唯一约束保证一个全局工位最多有一个未释放租约。后端掉线、router 重启、
HTTP 回复丢失和缩容都不会自动释放租约。释放需要匹配身份的 `execution_released`
或对应后端 reconcile 的确定清理结果。缩容会保留超出新容量的活动工位供停止和
清理使用，不会把它们重新分配。

stop、reconcile、事件及 ACK 按 execution 的后端归属处理。策略会话绑定后不能
改绑；logical process ID 与物理容器 ID 分开保存。观察到同工位冲突或只有 GPU
活动 ID、无法确定其工位的执行时，保留占用并隔离相关资源，不能凭猜测补成 idle。

## 并行运行约束

自定义 worker 容器使用 `--ipc private --shm-size 4g`，为每个容器隔离 IPC 并提供
4 GiB 的 `/dev/shm`。不同 PID namespace 内的进程可能复用相同 PID；Kit/Carbonite
按进程生成的同名共享状态在 host IPC 下可能发生冲突，因此并行 worker 必须保持
private IPC。这里的 4 GiB 是共享内存容量，与 GPU 显存预算分别配置。

`execution_released` 缺少有效显存数据时，由 node 按事件所属 GPU 实时采样并补齐
`memory_free_mib` 和观测时间后上报。采样失败或未取得该 GPU 的有效读数时，事件留在持久化
outbox 中等待重试，保持清理事件可恢复。

调度循环只有生成新命令时才唤醒命令长轮询。空轮询不会相互唤醒，从而避免轮询
线程持续争用调度锁，阻塞节点心跳和控制台状态请求。

## 显存与启动预留

控制台容量是并发上限，不保证有足够显存同时启动 N 个任务。scheduler 同时检查
真实剩余显存、安全余量以及尚未完成观测的启动预留：

- custom10 每个执行分别计算启动预留，同任务、同 seed 的不同执行也分别计费。
- RoboDojo 按其 resident 世界计算冷启动；已有 warm world 的实际占用已经反映在
  GPU 显存采样中，不能再次当作未启动的世界重复扣除。
- 混跑期间的预留跨后端合并；某个执行的稳定事件不能替另一个仍在启动的执行
  清除稳定屏障。
- 当前每个启动单位使用 scheduler 的 `GPU_STARTUP_BUDGET_MIB=4096`。这是调度
  预算，不是容器显存上限，也不是所有任务实际峰值的证明。实机并发应逐步增加。

RoboDojo 的稀疏工位已有支持：没有分配给 legacy 的位置为 `None`，不执行策略、
不建立任务评分，不等待 custom 容器完成。但 resident world 仍按容量 N 创建
环境，空槽可能保留机器人、相机及背景开销，不能按零显存估算。第一次向原空槽
分配 legacy 任务还可能需要等待当前 legacy world 排空并重建。这不会要求另一个
custom 容器结束，但会影响该 legacy 任务的启动时间。

## 配置与容量恢复

仅修改已部署私有环境文件中的相应键，保留现有密钥、节点 ID、资产、依赖、镜像
和数据库路径，不用 example 文件整份覆盖生产配置：

```dotenv
# runtime.env 与 router.env 必须一致
CUSTOM_BENCHMARK_GPUS=0,1,2,3

# 仅 router.env
CUSTOM_BENCHMARK_ROUTER_MODE=mixed
```

服务仍需要已有的 enabled 配置；有效容量由控制台下发，不能用 bootstrap 容量
代替调度器的配置。GPU 列表只填写这台节点实际管理的 GPU。

router 将 desired 容量及操作身份持久化，并检查两个后端实际报告的容量。
legacy runtime 重启后若丢失内存容量，router 使用持久化的新操作 ID 恢复配置；
同一次恢复重试沿用 ID，观测确认后结束。旧配置即使曾部分失败，也不能在新配置
之后重试并覆盖新意图；旧的 pending 恢复操作同样必须被新目标替代。

## 从 fixed/shared 迁移

1. 关闭新任务准入并等待现有执行完成清理；核对两个后端及 router 的执行记录，
   包括 pending、forwarding 和 unresolved。不能只看控制台显示的任务数量。
2. 用 SQLite backup API 备份服务状态库及配置，保留已有 execution、command、
   lease 和事件记录。不要删除数据库、WAL 文件或租约来制造空闲状态。
3. 发布 router 和 scheduler 的配套变更，先保持全局容量为零。首次进入 mixed
   会检查旧 shared 执行归属是否已经清理；不确定的旧 start 会阻止迁移。
4. 核对 node 身份、GPU 列表、两后端实际容量和全局工位数量，再逐步恢复容量。
   确认从不同 benchmark 发出的任务确实进入不同全局工位。
5. 实机验收至少覆盖同卡两个后端并行、各自停止、执行结束、HTTP 超时、后端及
   router 重启、容量缩减和显存余量。这些检查完成后才能报告通过实机混跑验收。

现有 worker 镜像可用于当前 host 控制层的混跑变更，前提是镜像中的 worker、
仿真代码、任务清单及资产契约仍对应已验证版本。若同时改了这些容器内代码，
必须另行发布镜像；只同步宿主机源码不会更新镜像里的 worker。

## 不确定 start 的取消

start 超时不等于后端没有收到。若它仍处于 `forwarding`，一次 reconcile 返回
`absent` 也不能证明原请求以后不会到达。此时取消记录为持久化的
`cancel_requested`，保留工位隔离；后续确认原 start 已被后端接收后才向其发送 stop。

如果始终无法确认原 start 是否送达，工位可能继续显示等待或未知。这是有意保留的
隔离，不会为了完成取消而重新提交 start、创建策略会话，也不会自动删除租约。
应检查后端命令日志、执行数据库、对应容器或 resident run 标记，完成明确核对后
按恢复流程处理。不能因任务在页面上显示“已停止”就把同工位交给另一个后端。

## 本地验证入口

设置 `PYTHONPATH` 包含 `CustomBenchmark/src` 后运行：

```text
python -B -m unittest discover -s CustomBenchmark/tests -p "test_mixed*.py"
```

[test_mixed_router.py](tests/test_mixed_router.py) 覆盖并发工位、取消、恢复、身份、
事件和容量边界；[test_mixed_capacity_order.py](tests/test_mixed_capacity_order.py)
补充部分失败的旧配置、新意图替换、恢复操作跨重启及观测确认后停止重试的回归。
这些测试不启动 GPU 仿真、策略任务或大模型请求，不能替代真实显存和物理执行验收。

IPC 参数和释放事件显存补齐已通过本地回归。在 63 的同一 GPU 上，原 host IPC
单实例 hold 探针正常完成；两个实例并行时，第二个退出码为 139，另一个卡住后由
验证脚本定向停止。仅改为 private IPC 和 4 GiB 共享内存后，两个实例均以 0 退出，
各执行一次保持动作，头部、左腕、右腕各生成两帧，耗时分别约 111 秒和 106 秒。
验证使用相同镜像、任务和布局，未调用大模型。hold 探针不尝试完成任务目标，
其任务结果为未成功；这些检查不能作为十项任务已成功或策略成功率的依据。

## 2026-12-08 发布记录

- CustomBenchmark 全量 213 项、调度发布候选 114 项回归通过；mixed 路由及容量专项
  共 42 项。另有真实 Scheduler + Node + Router 整合测试，使用模拟执行后端。
- 211 仅发布并重载 scheduler；63 仅发布 router、mixed_router、node agent 并重载
  node/router。两个仿真 runtime、策略服务、web 和 SAM3 的进程保持不变。
- 私有 router 配置仅改 `CUSTOM_BENCHMARK_ROUTER_MODE=shared` 为 `mixed`。
  镜像、资产、策略包和数据库路径未变；代码、配置与状态库均保留发布备份。
- 先排空入口、验证每卡 1 个工位，再恢复 GPU 0/1/2 各 5 个、GPU 3 为 1 个工位。
  总量仍为 16；GPU 3 若需两个任务同卡运行，须有至少两个工位且满足显存预算。
- 用户停止的 `custom_benchmark_all` 批次保持 `stopped`，未创建或恢复评测任务。
- 节点日志中 13 条 11 月的 `waiting_runtime` 记录经只读核对，在当前调度库中没有
  对应 command 或 assignment，且节点不从此表自行重放。原记录保留，未清理数据库。

证据位于 `outputs/custombenchmark_mixed_20261208/`，包括 `final-validation.json`、
`scheduler-reload.json`、`old-command-proof.json` 和 `211/validation.json`。
63 发布备份位于
`/data2/skylar/custom-benchmark/deploy_staging/mixed-rollout-20261208T123034.179093Z/`。

## 2026-12-08 并发启动与状态上报修复

- 211 已发布并重载调度长轮询修复；91 项相关回归通过。
- 63 已发布释放事件显存补采样，仅重启 node；41 项相关回归通过。
- 63 已发布自定义 worker 的 private IPC 启动参数，仅重启 custom runtime；
  118 项服务相关回归通过，worker 镜像和资产版本未变。
- 同卡双实例的无大模型 hold 对照证据在
  `outputs/custombenchmark_nine_tasks_20261208/mixed-isolation-verification.json`。
  失败的 host 对照剩余实例已定向停止，private 两个实例正常退出；没有重跑用户批次。
- 文件备份分别保留在 63 的 `deploy_staging/node-release-telemetry-h9mhbxob/`
  与 `deploy_staging/worker-private-ipc-cmmoq9t5/`。调度修复记录位于
  `outputs/custombenchmark_mixed_20261208/frontend_repair/release/`。
- 最终检查已恢复 5/5/5/1 共 16 个空闲工位，节点在线、三个 runtime 接口就绪；
  验证容器全部退出，用户批次仍为停止状态。证据：
  `outputs/custombenchmark_mixed_20261208/frontend_repair/final211.json` 与
  `outputs/custombenchmark_nine_tasks_20261208/mixed-repair-final.json`。

### 覆盖重跑导致控制台无数据（2026-12-08 21:26）

用户选择“覆盖已有记录”后，旧实现持有调度全局锁调用结果清理；
清理前的 `list_batch()` 又触发全部历史策略目录的图片索引。
现场从 21:13 至约 21:18 阻塞了心跳和状态查询，状态 API 返回 8 秒超时；
恢复登记后，该轮 10 个尚未开始的执行被标记为 `execution_lost_after_node_disconnect`。
只读独立复现的 3 次调用栈均停在历史图片索引，18 秒仍未完成。

- 覆盖清理移出调度锁及 SQLite 事务，用批次级维护占用阻止同批次并发变更。
  清理失败不排队，其他批次与节点心跳正常处理。
- 删除只读取目标批次身份元数据。全局历史索引仅构建摘要；
  图片和单元代码在打开具体回放时加载，详情缓存最多保留 16 条。
- 前端先显示节点、工位、批次，刷新查询设置 12 秒截止；
  策略清单查询在调度器不可用时不再逐个追加 30 秒注册请求。

本地调度 100 项、Web 26 项回归通过；Linux 隔离环境结果存储与回放 40 项全部通过。
同一份线上历史数据的冷查询降至 1.31 秒，隔离进程峰值内存约 31 MiB。
21:25 发布了 5 个文件并仅重载 211 调度和 Web 服务，63、策略接入和 SAM3 未重启。
连续 3 轮检查全部状态接口返回 200：节点和工位约 6–12 ms，批次列表约 0.36–0.49 秒；
节点在线，5/5/5/1 共 16 工位空闲。该轮 10 条异常保留，未自动重跑或调用大模型。
发布、备份、回归及最终接口证据位于
`outputs/custombenchmark_mixed_20261208/restart_repair/`；
211 数据库备份为 `/home/skylar/overwrite-repair-20261208T132520Z/scheduler.sqlite3`。
