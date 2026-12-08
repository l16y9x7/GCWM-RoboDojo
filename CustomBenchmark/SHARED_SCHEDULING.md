# 共享 GPU 调度

**历史发布记录：2026-12-08 20:33 已升级为同卡 `mixed`，见 [MIXED_SCHEDULING.md](MIXED_SCHEDULING.md)。**
以下记录 20:00（北京时间）上线 211 / 63 的 `shared` 整卡交接版本。该版本使用 `shared`
模式，GPU 0–2 各 5 个工位、GPU 3 为 1 个工位。211 已确认 16 个工位均支持
RoboDojo 与 custom10 的全部 10 个任务；实际并发仍受显存与工位状态限制。
本次完成服务重载、容量同步及能力检查，没有重新启动用户停止的批次。
运行策略后的完整双向 GPU 交接仍需实际执行验收。

## 模式与资源归属

| 模式 | 行为 |
| --- | --- |
| `fixed`（默认） | 保留现有部署：GPU 3 单工位接收 custom10，其他 GPU 接收 RoboDojo。 |
| `shared` | 既有调度器在配置的 GPU 中选择兼容空闲工位，GPU 可在两种 benchmark 之间切换。 |

两种模式均复用已有 `sim_node`、节点 ID、GPU 资源池和工位命名，不启动第二个节点
代理，也不重复注册同一块物理 GPU。任务标识始终包含 benchmark、版本、任务、
Seed 和布局；custom10 使用自身镜像、资产、依赖、输出目录及评分代码。

共享的是 GPU 调度资源，**同一块 GPU 同一时刻只由一种 benchmark 使用**。
多个 GPU 可以分别执行不同 benchmark，同一 GPU 可以按容量接收多个同类任务。
实际可启动数量仍受在线状态、工位占用、GPU 显存预留和启动预算限制。

## 配置

路由器环境：

```dotenv
CUSTOM_BENCHMARK_NODE_ID=<既有节点 ID>
CUSTOM_BENCHMARK_ROUTER_MODE=shared
CUSTOM_BENCHMARK_GPUS=0,1,2,3
```

独立 runtime 环境：

```dotenv
CUSTOM_BENCHMARK_NODE_ID=<同一既有节点 ID>
CUSTOM_BENCHMARK_GPUS=0,1,2,3
CUSTOM_BENCHMARK_WORKSTATIONS_PER_GPU=1
```

`GPUS` 指定可参与共享的 GPU，须在两个服务中一致。`WORKSTATIONS_PER_GPU` 是
runtime 启动默认值，最终容量来自控制台经节点下发的 `configure_workstations`，
包含全局默认和每个 GPU 的覆盖值。容量设为 0 表示关闭新任务入口；已有执行仍
保留到清理完成，不会因下调容量被隐式终止。旧的 `CUSTOM_BENCHMARK_GPU=3`
继续兼容单卡配置；未指定 `ROUTER_MODE` 时仍为 `fixed`。

节点仍连接本机 `25620` 路由器，旧 runtime 仍为 `25600`，独立 runtime 为
`25610`。共享模式不改变控制台地址、策略接入协议或用户选择策略的方式。

## 切换与执行

1. 控制台按 benchmark/version/task 能力、工位状态和资源预算选中工位，预留
   execution 与 simulation run，并下发启动命令。
2. 路由器读取 GPU 当前归属。目标 benchmark 不同时，先关闭源后端该 GPU
   的容量，等待已有执行结束和物理资源真正释放。
3. 源 GPU 必须无活跃执行、无残留工位和 warm worker；旧 runtime 还需明确
   上报 `release_confirmed=true`。进程状态看似空闲或仅容量为 0 不足以交接。
4. 确认释放后打开目标 runtime 的容量，再转发原启动命令。切换等待和重试
   保留原 `execution_id`、`simulation_run_id` 和命令身份，不另建评测任务。
5. 停止请求、重试、重启对账和结果事件都按原执行身份处理；切换期间取消的
   待启动任务不得在稍后的重试中重新启动。未确认清理的 GPU 保持隔离。

## 并行方式与预算

custom10 当前是**每次 execution 一个独立冷启动容器**。同 GPU 的多个工位
对应多个容器，而不是把多个环境放入一个 RoboDojo resident world。调度器须
按每个 custom execution 分别计算启动预算，不能使用旧 resident world 的
“只启动一次”估算。扩容是否提高吞吐取决于实际显存和冷启动成本。

离线回归测试能验证命令、容量、身份、重试、排空和隔离逻辑；它们不能替代
63 上的真实 GPU 释放与切换验收，也不代表策略已经完成这些任务。上线需记录
服务版本、镜像、配置、工位能力及切换验收结果，随后再由用户创建评测批次。

## 2026-12-08 发布前验证

- CustomBenchmark 全量回归通过 171 项，其中共享路由 26 项覆盖双向交接、
  启动响应丢失、取消、清理未完成、重启、容量降零、身份和幂等边界。
- 使用真实 SchedulerService、SimNodeAgent 和 SharedRouterService、模拟执行后端
  的 3 项整合测试通过；验证 GPU 0 等待释放时 GPU 1 继续执行且节点保持在线。
- 控制台共享调度、节点、原调度恢复及 HTTP 回归通过。节点按有效容量比较，
  支持恢复默认，并为 0→1→0 配置循环生成新的操作身份。
- 63 的隔离 Linux 容器中，本地旧运行服务完整 56 项测试通过；保留远端其他改动的
  三方合并候选通过本次相关的 12 项测试。此前直接套用本地全部测试到远端候选时，
  发现原有开始时间接口的 str/tuple 差异，已核实候选内部接口一致，未覆盖该历史差异。
- 上述均未运行真实 GPU 调度切换或策略，不涉及 LLM 请求。线上服务、容量和
  路由模式未变更，仍使用原来的 fixed 部署。

本地候选、原始备份、差异和校验值在
`outputs/custombenchmark_shared_20261208/63/` 与
`outputs/custombenchmark_shared_20261208/211/`。
发布前 211 候选的只读检查已通过，当时尚未执行写入和重启。现有控制台启动脚本没有
仅重启 scheduler 的选项；实际发布需要分别处理 scheduler、节点和两个运行后端，
并在停止原运行服务前确认所有相关 GPU 都没有活动任务。

## 2026-12-08 上线记录

- 先关闭新任务入口，确认用户停止的任务已清理、旧容器退出，备份代码、私有配置
  及四个 63 状态库；数据库使用 SQLite backup API 保存。
- 63 发布 5 个自定义运行控制模块，以及旧 runtime 的物理释放确认、节点代理和
  benchmark registry 补丁。旧 runtime 使用保留服务器既有修改的合并候选。
- runtime/router 设置同一 `GPUS=0,1,2,3`，router 切换为 `shared`；保留现有镜像、
  镜像 ID、资产、依赖、端口及认证配置，没有重建仿真镜像。
- 211 更新 registry 和 scheduler，仅重载 scheduler；web、policy-access、SAM3
  的进程未重启。节点重新对账后释放了此前已停止执行的工位记录。
- 先验证每卡 1 个工位，再恢复原容量 `5/5/5/1`。最终验收确认节点 online、
  router ready、16 个 idle 工位均声明两类 benchmark 能力、四卡显存采样稳定，
  custom10 使用每次执行独立计算的冷启动预算。
- 用户批次 `batch_2176194f54e04934` 保持 `stopped`，未创建或启动评测任务。

上线证据见 `outputs/custombenchmark_shared_rollout_20261208/`，其中
`final-validation.json` 为 211 在线验收，`scheduler-reload.json` 记录单服务重载；
63 发布备份与状态库位于
`/data2/skylar/custom-benchmark/deploy_staging/shared-rollout-20261208T115228.711114Z/`。
原 `outputs/custombenchmark_shared_20261208/validation.json` 是发布前的离线验证快照，
其 `not_deployed` 状态不代表本次上线后的状态。
