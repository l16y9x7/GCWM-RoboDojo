# RoboDojoGo

Workstation-oriented platform for RoboDojo policy evaluation. The legacy
`demo_web_batch` checkout is a reference only; it is not imported or started
from this project.

## Current Modules

- `core/`: shared identities, state models, codecs, and scheduling models.
- `task_scheduler/`: 211 batch scheduler, persistence, node command API, and
  recovery coordination.
- `policy_xpolicylab/`: policy validation, process/session management, and
  XPolicyLab adapter. Policy package smoke checks are under `src/smoke.py`.
- `sim_node/`: 63 node agent for registration, GPU/host sampling, SSH tunnel
  supervision, scheduler command forwarding, runtime status aggregation, and
  reconnect-safe event delivery. Docker/Isaac lifecycle stays in the RoboDojo
  simulation execution layer.
- `tests/fixtures/`: test-only fake nodes and policy endpoints. These fixtures
  are not deployment entry points.

## Validation

Run the local suite without RoboDojo, Isaac Sim, CUDA, containers, or GPU use:

```bash
python3 -m unittest discover -s tests -v
```

The tests exercise scheduler state transitions, HTTP command/event exchange,
policy session queues, resource gating, explicit item retry, node-agent
forwarding/recovery behavior, and node-loss reconciliation. The local runtime
HTTP adapter is defined in `sim_node/README.md`; RoboDojo container execution
is not implemented yet.

### 指定任务的布局

创建批次时，自动分配使用 Seed 0、1、2，手动分配使用所选 Seed。布局留空时，每个 Seed 从该任务的已保存编号中按升序取前 N 个；填写编号时，每个 Seed 使用输入的编号，每个组合运行一次。表单读取 `web/layout_catalog.json`，其中保存 63 的 `Assets/Eval_Layout/RoboDojo/arx_x5/<seed>` 中各任务实际存在的数字后缀。布局资产增删后需同步此清单。

### 固定布局的命令回放

在 **任务记录 → 总台任务记录** 中选择批次和一次运行。列表标出可回放的命令数，详情可按命令结束步重建场景、查看三个相机以及下载状态。**原工位池快照** 按归档中已有的任务、seed 和布局筛选。旧版状态快照支持的操作由其数据决定。

Web 服务通过 `COMMAND_REPLAY_URL` 和 `COMMAND_REPLAY_TOKEN` 访问专用仿真 worker。worker 在具有 RoboDojo 依赖和 GPU 的独立环境内启动，使用同一 token，旧快照目录只读，作业目录可写。启动示例使用本地回环地址。

```sh
python -m sim_execution.command_replay --archive /old-results --jobs /command/jobs --host 127.0.0.1 --port 29564
```

显式布局运行归档 `actions.json`。Web 端从同一批次、同一 simulation_run_id 读取策略原有的 `tool_turns.json`。命令步数之和等于实际动作数且任务、seed、布局一致时才提供回放。恢复和回放都使用新的离线仿真进程；下载内容是命令结束时的物理状态，策略会话和模型上下文由原策略管理。
