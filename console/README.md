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

### 指令快照与策略续跑

在「任务记录」中可按指令编号和起止步数查看该次运行的快照。左侧「指令快照」可按任务、Seed、布局、运行和指令筛选，查看三个相机视角或恢复指令结束时的物理状态。

在同一任务下把需要的快照加入续跑批次，点击「创建批次并选择策略」，再到运行总览选择已登记、通过检查的策略服务。每个快照对应一个调度项。调度器按节点报告的兼容能力、工位状态、显存和策略容量分配工位。每项使用自己的新策略会话，并在恢复后的现场采集第一帧。续跑结果记录来源运行和指令号。单独执行「恢复物理状态」或「回放」同样进入工位队列，使用离线仿真进程。

仿真端通过现有结果接口上传实际动作和逐步采集的物理状态与图像。总台按批次和仿真运行编号读取策略的 `tool_turns.json`，待日志与动作步数对齐后归档。默认归档路径为视频目录同级的 `command_snapshots/<任务组>/<任务>/<运行>/command_0001.json`。可在 `task_scheduler/.env` 通过 `COMMAND_SNAPSHOT_STORAGE_DIR` 指定 Web 和调度器共同使用的目录。

部署此分支时同步更新总台 Web、调度器、仿真节点代理和 RoboDojo 仿真运行时。63 上通过 `sim_execution/start.sh build` 构建含本分支源码的镜像，再按现有维护流程重建受管容器并重启节点服务。GPU 取自节点的 `SIM_NODE_GPU_INDICES` 和运行时的 `SIM_EXEC_GPU_INDICES`，两者应与现场工位配置一致。策略包沿用总台现有的登记、调用和结果保存流程。
