# RoboDojo 仿真执行层设计

> 状态：设计稿。本文负责 RoboDojo 源码、Docker 运行时、Isaac Sim 进程和进程内工位环境。63 节点连接、GPU 主机采样和节点级隧道由[仿真节点层设计](仿真节点层设计.md)负责。

## 1. 目标与边界

将可维护的 RoboDojo 源码作为仿真执行基线，形成可在 63 直接部署的运行单元。旧 `RoboDojo-Jasper` 只作为运维经验参考，不再作为源码挂载覆盖层。

本层负责：

1. RoboDojo/Isaac Sim 镜像构建和版本固定。
2. 宿主机侧 Docker 运行管理器，以及容器启动、停止、重启、检查和日志查看。
3. 每个 GPU 仿真运行实例的 Isaac Sim 进程和进程内工位环境。
4. 工位环境的准备、执行、采样、结果回报、清理和释放。
5. 向 `sim_node` 提供稳定的本机控制和状态接口。

本层不负责批次排序、任务分配、策略服务启动、动作队列可靠投递或 211 Web 页面。

## 2. 代码与部署形态

| 部分 | 目标 |
| --- | --- |
| 源码仓库 | 本地 RoboDojo checkout 后续整理为 `RoboDojoGo-Sim` |
| 策略适配包 | `XPolicyLab/policy/<policy_name>`，按 RoboDojo 原有 XPolicyLab 入口加载 |
| Docker 镜像 | 从 RoboDojoGo-Sim 源码和固定依赖构建 |
| 资产 | 使用 63 已安装资产目录挂载；不复制、不重新下载 |
| 节点代理 | `sim_node` 只调用本层的本机控制接口 |
| 运行管理器 | 63 宿主机上的 `start.sh` 和少量配置/状态文件 |

分支或目录重命名尚未执行。此名称用于后续代码组织，不触发当前仓库操作。

## 3. 宿主机运行管理器

RoboDojo 仿真执行层提供一个轻量 `start.sh` 作为运维入口，避免把 Docker 命令散落在节点代理和人工操作中。初版命令保持简单，具体参数以后按实际容器确定。

| 命令 | 作用 |
| --- | --- |
| `./start.sh start` | 按 GPU 配置创建/启动仿真容器和执行进程 |
| `./start.sh stop` | 优雅停止平台管理的容器和仿真进程 |
| `./start.sh restart` | 依次停止并重新启动，生成新的运行实例身份 |
| `./start.sh status` | 查看两个 GPU 运行实例、容器、进程和工位摘要 |
| `./start.sh check` | 检查 Docker、GPU、镜像、资产挂载、端口和健康接口 |
| `./start.sh logs [gpu|container]` | 查看指定运行实例日志 |
| `./start.sh containers` | 查看本层管理的容器，不扫描或清理未知容器 |
| `./start.sh help` | 输出命令和配置说明 |

脚本只操作带有平台标签的容器，例如 `robodojo-go-sim` 和对应 GPU 标签；不得通过模糊名称杀宿主机进程。`stop/restart` 必须使用容器身份、启动时间或 Docker label 校验，避免误伤其他 Isaac Sim、RoboDojo 或用户进程。

## 4. 容器和资产边界

1. 每个 GPU 先对应一个平台管理的 Docker 运行实例；首期每个运行实例启动一个 Isaac Sim 进程。
2. 容器内运行平台维护的 RoboDojo 源码和 XPolicyLab，不挂载旧 `RoboDojo-Jasper` 源码目录覆盖容器路径。
3. 63 已有资产以明确的 volume mount 提供给容器；宿主机路径、容器路径、读写权限和资产版本写入运行配置。
4. 镜像 digest、RoboDojo commit、子模块版本、资产挂载和 GPU UUID 随运行实例记录。
5. 容器是依赖和进程运行边界，不是工位边界；同一 Isaac Sim 进程内工位共享 GPU、Kit 上下文和场景推进循环。
6. 容器不挂载 Docker socket；Docker 生命周期由宿主机运行管理器执行。

## 5. 进程与工位模型

```text
GPU 2 → Docker runtime 2 → Isaac Sim process 2 → workstation env 0..N
GPU 3 → Docker runtime 3 → Isaac Sim process 3 → workstation env 0..M
```

工位是进程内逻辑环境，不是容器、GPU 或 OS 进程。每个工位拥有独立的 `environment_id`、`env_index`、任务状态、计时和执行身份；共享进程故障域和 GPU 显存。

当前实现先保留以下能力边界：

- 同进程多工位的创建、观测、动作、计时和结果归属通过冒烟链路验证。
- 不预设同进程异任务类型一定可混跑；需要时按已验证的兼容任务组分配。
- 单工位完成后是否能独立 reset/release，必须由 RoboDojo 的实际环境接口确认。
- 在释放确认前，工位保持占用或异常隔离，不能被新任务覆盖。

## 6. 本机控制接口

仿真执行层向 `sim_node` 提供本机控制接口。接口形式可以是本机 HTTP、Unix socket 或受控 CLI，由实现阶段选定，但语义保持一致：

| 操作 | 主要输入 | 主要回报 |
| --- | --- | --- |
| `status` | 无或运行实例 ID | 容器、进程、工位、版本和错误摘要 |
| `start_execution` | 执行身份、任务、工位请求、策略会话引用 | `accepted`、`preparing`、`running` 或错误 |
| `stop_execution` | `command_id`、执行身份 | 停止请求接收和最终清理状态 |
| `release_workstation` | 执行身份、工位身份 | reset/销毁结果和 `released` |
| `reconcile` | 211/节点期望身份摘要 | 当前现场绑定、未完成命令和待回传事件 |

所有控制请求带 `command_id` 和完整执行身份。接口必须幂等：相同命令重复到达时返回已有处理结果，不重新启动任务。

## 7. 执行链路

```text
211 调度层创建 batch/item/execution/simulation_run
  → 211 策略层创建 policy_session_id
  → sim_node 将启动命令转给本层
  → 运行管理器确认对应容器/Isaac 进程可用
  → 本层预留并准备 workstation/environment
  → RoboDojo 通过 XPolicyLab 交换观测与动作
  → 本层回报 episode 开始、阶段、计时、判定和仿真采样
  → 任务结束后停止会话并清理工位环境
  → 本层回报 workstation_released
  → sim_node 汇总节点/GPU事实后回传 211
```

任务结果由 RoboDojo 的仿真判定产生。视频、周期帧和日志是独立产物；上传或采样异常不能反写任务成功/失败。

## 8. 健康检查、释放与恢复

本层需要同时报告三类状态：

1. 容器/Isaac 进程是否存在并响应控制接口。
2. 主仿真循环 heartbeat 是否继续推进。
3. 每个 `env_index` 是否有阶段或 episode 进度。

“等待策略动作”要和“仿真循环停止”区分。单工位无进度时，先尝试工位级停止或 reset；如果 RoboDojo 无法安全隔离，则将整个进程标记为异常并停止接收新工位。进程退出时，所有活跃工位进入待核实，不自动复制启动任务。

释放顺序固定为：结束执行会话 → 保存终态和本地日志 → reset/销毁环境 → 清理临时产物与身份绑定 → 进行工位健康检查 → 回报 `released`。释放失败时保持 `unhealthy`，由 211 恢复链路决定是否整进程重建。

## 9. 日志与冒烟打点

实现时不先假设所有能力成立，而是在关键边界写结构化日志。每条日志包含 `event_id`、`event_type`、UTC 时间、`node_id`、`container_id`、`process_id`、`workstation_id`，任务事件额外包含 `batch_id`、`item_id`、`execution_id`、`simulation_run_id`、`policy_session_id`。

至少打点：

| 阶段 | 日志事件 |
| --- | --- |
| 运行管理器 | `runtime_start_requested`、`container_started`、`container_check_failed`、`runtime_stopped` |
| 进程 | `simulation_process_ready`、`simulation_heartbeat`、`simulation_process_exit` |
| 工位 | `workstation_reserved`、`environment_ready`、`episode_started`、`episode_finished`、`workstation_released` |
| 控制接口 | `command_received`、`command_duplicate`、`command_rejected`、`command_completed` |
| 采样 | `resource_sample`、`simulation_sample`、`sample_upload_failed` |
| 恢复 | `reconcile_started`、`reconcile_result`、`recovery_blocked` |

日志用于冒烟定位链路断点，不新增第二套任务状态判断。

## 10. 实现计划

1. **运行基线**：整理 RoboDojoGo-Sim 的 Dockerfile、入口脚本、GPU 绑定和资产挂载配置。
2. **宿主机管理器**：实现 `start.sh` 的 `start/stop/restart/status/check/logs/containers`，只操作平台标签容器。
3. **单进程单工位**：打通本机控制接口、任务身份、episode 计时、判定、日志和释放。
4. **sim_node 适配**：接入节点注册、隧道、命令转交、状态汇总和事件回传。
5. **单进程多工位**：在真实 RoboDojo 进程内接入多个环境，观察身份、动作、结果和 heartbeat 是否串线。
6. **恢复链路**：加入命令幂等、断线对账、进程异常和工位释放失败的日志与状态处理。
7. **能力扩展**：根据冒烟结果决定是否启用独立补位和异任务混跑，不通过时按兼容组或整进程回收。

## 11. 迁移边界

迁移到 63 时需要替换 RoboDojoGo-Sim 源码、镜像、`start.sh`、最小节点配置和资产挂载配置。旧的 `RoboDojo-Jasper` 两个容器在新链路验证完成后再按迁移步骤停止；本设计文档不执行远端停容器操作。
