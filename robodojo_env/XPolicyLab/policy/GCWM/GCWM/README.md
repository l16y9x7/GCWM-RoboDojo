# GCWM

RoboDojo Agent Track 的打榜 agent。Python 包和命令是 `GCWM`。在这份 XPolicyLab 提交里，适配器目录是 `policy/GCWM`。代码派生自 PyRUA-Lean，来源和许可见 [`NOTICE`](NOTICE)。

语言模型在回合进行中写 Python，调用 `robo`。这个包把动作解成双臂关节目标，通过 XPolicyLab 的 websocket 交给 RoboDojo 自己的 evaluation client。评测用的机器人是 `robodojo_xpl_rgb`：三路彩色图和关节状态，没有深度图，没有 VLA。agent 收到的任务相关文本只有官方 Detail Description（`extra_info.detailed_instruction`），原样传入。

## 布局

- `src/GCWM/`：agent 循环（OpenAI 兼容接口）、`robo` API、IK、SAM3 测距、评测 host。
- 上一级 `policy/GCWM/`：XPolicyLab 适配器（`model.py`、`deploy.py`、`eval.sh`、`install.sh`）。

## 安装

策略环境里需要已经装好的 CUDA 版 `torch` 和对应的 `torchvision`。适配器在 `XPolicyLab/policy/GCWM`，本包在其下的 `GCWM/`。`install.sh` 用 `../..` 找 XPolicyLab：

```bash
cd XPolicyLab/policy/GCWM
bash install.sh
bash download_assets.sh
```

模型端：

```bash
export OPENAI_BASE_URL=https://YOUR_API_HOST/v1
export OPENAI_API_KEY=...
export GCWM_MODEL=<模型名>
```

环境变量前缀是 `GCWM_`（`GCWM_MODEL`、`GCWM_BASE_URL`、`GCWM_API_KEY_ENV`、`GCWM_RESULT_DIR`）。

## 跑一局

在适配器目录里跑。`action_type` 必须是 `joint`。

```bash
cd XPolicyLab/policy/GCWM
bash eval.sh RoboDojo stack_blocks no-checkpoint arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

不接仿真时看 API 和提示词：

```bash
cd <本仓库>
python -m GCWM api
python -m GCWM prompt
```

## 协议名

观察状态使用 `additional_info["robodojo"]`；`get_action` 等待时返回 `[{"robodojo": "wait"}]`，接入层通过策略 manifest 的 `control_protocol.wait` 识别该控制消息。更新协议后需重新登记策略并创建新实例和会话。通用操作知识在 `src/GCWM/knowledge/robodojo_xpl_rgb.md`。
