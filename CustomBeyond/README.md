# CustomBeyond 双 X5 进阶

这一组自建任务在控制台独立注册为 `custom_beyond/1.0.0`。原有十项仍用 `custom10/0.1.0`。新任务沿用双 X5 机器人、头部和双腕 RGB、关节动作与 25 Hz 接口。每局启动独立工作容器，复用现有调度器、策略接入和结果存储。

## 在控制台选择任务

新建批次时选择「CustomBeyond · 双 X5 进阶」。先查看可用工位，再按任务或测试集选择。下表是单个种子的局数。种子 0、1、2 一共覆盖 117 个配置。

| 范围 | 局数 | 用途 |
| --- | ---: | --- |
| 开发 | 26 | 每个任务的前两种布局，包含对应隐藏分支 |
| 仅配对 | 12 | 三个信息任务各两个开发布局，每种布局两个分支 |
| 迁移 | 13 | 每个任务留出一种布局及相应分支 |
| 全布局 | 39 | 开发与迁移合并，配对集已包含在内 |

绕障推盘、低棚钩取、双臂运载、定量分装颗粒、架桥承重、翻面识别归档、旋转工作台取件、开屉取物复位、天平辨重和中途改签都在 [清单](manifest.json) 中。三个配对任务分别是翻面识别、天平辨重和中途改签。同一布局的两个分支使用相邻的偶数与奇数编号。策略只接收公开观测、任务指令和时间信息。

## 部署与核验

1. 控制台仓库保留 `CustomBeyond/manifest.json`。若显式设置了 `CONSOLE_BENCHMARK_MANIFESTS`，清单列表也要包括它。调度器与 Web 都会加载基准注册模块。
2. 自建执行端与路由加载同一版 `CustomBenchmark/src`。将 `CUSTOM_BEYOND_ROOT` 指向包含清单、`runtime.lock.json` 和 `src/` 的发布目录。运行服务验证清单和源码、22 个机器人文件及镜像 ID。运行时必须向工位声明任务支持，单独添加菜单不能启动执行。
3. 可单独设置 `CUSTOM_BENCHMARK_PACKING_V2=1`。它对原 `custom10` 的常驻与独立工作器只读挂载已校验的分格装箱评分模块。旧工作器仅在空闲时替换。变更只作用于新运行。历史记录保留原评分，核查新版用 `metrics.scoring_version`。详见 [评分变更](../CustomBenchmark/SCORING_CHANGELOG.md)。
4. 部署前确认无运行批次、无活动分配、无待释放租约。保存原服务路径与镜像 ID。切换后检查执行端和路由状态、控制台 `/api/benchmarks`、任务清单以及节点逐工位能力。回滚时在相同空闲条件下恢复原服务环境和代码版本，不改写结果库。

## 本地验证入口

* [控制台到运行时的集成测试](../console/tests/test_beyond_integration.py) 使用 CPU 测试后端。
* [浏览器检查](../console/tests/beyond_browser_smoke.cjs) 会拦截写请求。
* [执行协议验证](tests/probe_platform.py) 使用独立数据目录、回环策略与结果端。传入 `--wire-only` 只检查通信，不启动 Isaac。
* [常驻工作器测试](../CustomBenchmark/tests/test_shared_docker.py) 和 [评分测试](../CustomBenchmark/tests/test_memory_packing_tasks.py) 分别覆盖旧容器复用、发布校验、翻转等价与反例。

### 2026-12-18 UTC 回放校验记录

双臂运载的独立回放发现，X5 夹爪控制器会限制单个物理步的目标位移。大幅开合时，策略的输入指令与控制器提交给关节的目标可能不同。回放验证分别检查两份数据。

1. 执行记录中的全量关节动作逐步匹配输入轨迹，核对所有步号与执行状态。
2. [独立回放探针](tests/probe_controller.py) 读取 X5 控制器提交的目标，将其按开度与方向归一化，再与策略收到的左右爪反馈逐帧相对照。容许误差仍为 `1e-5`。探针仅挂载到独立测试实例，不向策略添加字段。通信测试仍要求夹爪指令原样回传。

一次真实物理回放走完 277 步，共 278 帧，得 100 分。全部动作一致，554 个反馈值与控制器目标间的最大误差为 0，其中 12 个反馈值与输入指令存在差异。结果仅代表该条参考轨迹。可用 [6 个离线用例](tests/test_probe_platform.py) 检查错发指令、反馈丢失或错位等异常。

从仓库根目录执行，使用 Python 3 且已安装 NumPy。

```sh
PYTHONPATH=CustomBenchmark/src python -B -m unittest discover -s CustomBeyond/tests -p 'test_probe_platform.py'
```
