# 工作区归并说明

归并日期：2026-12-01。目标：`/data4/robodojo/GCWM-RoboDojo`，在原 `develop` 分支 `40803c0` 上保留未提交修改，交由维护者 commit / push。

## 目录与调用关系

- `src/robodojo`：由 PyRUA-Lean 派生的 agent，提供模型循环、机械臂动作、RGB 定位、XPolicyLab bridge，以及本地/远程 SAM3。
- `console`：来自 RoboDojoGo 的控制平台，包括 Web、调度器、策略管理、仿真节点代理和结果管理。
- `robodojo_env`：完整的第一方仿真代码、任务配置、评测客户端与 `sim_execution`。它负责执行环境，并非另一份 agent。
- `robodojo_env/XPolicyLab`：保留策略服务、WebSocket/RPC 通讯、数据处理与必要的包入口；不带其他大型策略模型。

调用方向：Web → scheduler → sim_node → sim_execution → 仿真评测客户端 → policy access / XPolicyLab 策略进程 → `src/robodojo`。策略进程通过共享 SAM3 HTTP 服务完成分割。

`console/policy_xpolicylab/package/robodojo` 是平台适配器的修改入口；`tools/prepare_workspace.py --policy-only` 将白名单文件复制到 `robodojo_env/XPolicyLab/policy/robodojo`。使用实体文件让 Docker 上下文不依赖仓库外的软链接。原 `integrations/xpolicylab/robodojo` 保留独立评测用途。

## 来源

| 内容 | 来源工作区 | 当时 HEAD |
| --- | --- | --- |
| 控制台、调度、策略接入 | `/data4/skylar/Jasper/RoboDojoGo` | `290a590` |
| 仿真、任务、评测与执行层 | `/data4/skylar/Jasper/RoboDojo` | `6910890` |
| agent 动作、bridge、SAM3 与相关测试 | `/data4/skylar/GCWM-RoboDojo` | `00d98b3` |
| XPolicyLab 核心 | `/data4/skylar/Jasper/RoboDojo/XPolicyLab` | `5d0be1499634d3176258c8f2e31f5fe816497b0a` |

上述第一方来源含未提交的工作区修改，因此内容以归并时的工作区为准，不仅是这些 commit。源工作区保持原样。agent 位于 Jasper 外，是 Jasper 平台实际引用的依赖。

IsaacLab 和 CuRobo 的来源及精确 commit 记录于 `robodojo_env/dependencies.lock.json`。本机已从源机器的本地仓库准备到 `robodojo_env/third_party`；该目录被 Git 忽略，其他机器运行准备脚本即可重建。没有复制运行数据库、结果、模型权重、仿真资产或真实凭据。

## 接口对齐

- 补齐 `robodojo` manifest，策略目录默认解析到本仓库的 XPolicyLab。
- 策略解释器支持 `ROBODOJO_POLICY_PYTHON`，启动/校验路径能找到本仓库 agent 和 XPolicyLab。
- 平台适配器支持统一的 `ROBODOJOGO_MODEL_API_*` 配置，与控制台启动时的环境变量处理一致。
- 同步支持远程 SAM3 的 agent；共享服务默认从本仓库加载 backend。
- 同步评测客户端的 policy access session、wave 路由及生命周期参数，CLI 支持 `--additional-info`。
- 已释放工位的当前 execution 仍接收结果登记和产物回传事件；旧 execution 的迟到事件仍被过滤。
- 将旧的“运行中禁止调整工位池”测试更新为当前已实现的在线调整约定。
- 安装脚本在此工作区使用依赖锁定文件；Docker 无 Git 元数据时显式提供 CuRobo 构建版本。

## 部署配置

控制节点先运行 `python tools/prepare_workspace.py --policy-only`。仿真节点构建前运行不带此参数的准备命令。已有依赖目录的 HEAD 与锁不符时，脚本报错，不覆盖该目录。

按对应的 `.example` 模板创建本机配置：

- `console/policy_xpolicylab/.env`：策略接入端口、token；`ROBODOJO_POLICY_PYTHON` 指向装有 agent/XPolicyLab 依赖的 Python。
- `console/policy_xpolicylab/model_api/.env`：统一模型 URL、名称和 key。
- `console/policy_xpolicylab/model_api/sam3.env`：SAM3 Python、GPU、权重路径及服务地址。
- `console/task_scheduler/.env`：调度器、Web、结果归档路径和 token。
- `console/sim_node/.env`：节点 ID、GPU、调度/执行层地址、token 与 SSH 隧道。
- `robodojo_env/sim_execution/.env`：Docker 镜像、资产挂载、结果目录、GPU 与策略接入参数。

仿真模板中的 `/data3/...` 是原节点 63 的资产示例，部署到其他节点须调整；资产内部若包含历史绝对路径，可保留兼容挂载项。SAM3 权重默认位于 `console/policy_xpolicylab/model_api/checkpoints/sam3.pt`。实际凭据、权重和资产不进入 Git。

控制台入口：`bash console/start.sh start`。仿真镜像构建：`bash robodojo_env/sim_execution/start.sh build`。仿真执行层入口：`bash robodojo_env/start.sh start`。这些动作需先完成机器配置；此次归并未启动/重启服务，也未运行 Docker 构建或真实 GPU 仿真。

## 验证

在目标仓库使用 Python 3.11、pytest 8.4.2 验证：

- agent：89 passed。
- 控制台：153 passed。
- 仿真评测/执行层：66 passed。
- 策略目录发现：`robodojo` 的 manifest、Model 接口和运行环境导入检查通过。
- CLI `client --additional-info ... --dry-run` 通过。
- 使用替身解释器验证两个适配器目录均正确接收统一模型配置并找到 XPolicyLab server，不请求真实模型或 SAM3。

回归命令（从仓库根目录，Python 环境需安装相应测试依赖）：

```bash
export PYTHONPATH="$PWD/src:$PWD/console:$PWD/console/tests:$PWD/robodojo_env:$PWD/robodojo_env/XPolicyLab"
python -m pytest -q tests
(cd console && python -m pytest -q tests)
(cd robodojo_env && python -m pytest -q tests)
```

本机测试日志保存在被忽略的 `var/consolidation/`，测试用 `.venv` 也被忽略。离线测试不代表真实模型、SAM3 权重、Docker 镜像和 GPU 仿真已完成端到端验收。
