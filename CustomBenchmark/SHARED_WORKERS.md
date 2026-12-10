# 自建仿真共享工位 · 2026-12-10

本次只涉及 custom10 和控制台。官方环境、策略、任务资产及评分规则保持原样。

## 在 63 验证

用 skylar 在解压目录执行，选择空闲 GPU。默认读取
`/data2/skylar/custom-benchmark/config/runtime.env`，其他路径可用 `--env` 指定。

```bash
python3 tools/check_shared_image.py --gpu 0
```

脚本基于本机已有的 custom10 镜像生成独立标签，挂载当前资产和扩展，断网运行。
不会重启服务、修改线上配置或请求模型。验证两个工位的图像、状态、独立推进、
同槽重置和切换到不同求解器。成功必须看到 `Probe passed`，保留随后输出的镜像标签和 ID。
未通过时保留原部署，回传日志。该检查不覆盖全部任务得分一致性。

## 上线与回退

等 33 的配套调度改动合入并重启控制台，再选择空闲窗口切换。仅在 33 暂存包时做到验证即可。
63 的包内 src 是完整的自建运行时代码。以下示例用 systemd 覆盖文件指定代码路径，
保留 /data3/CustomBenchmark 旧目录和旧镜像。先核对实际服务名及启动方式。
解压目录必须长期保留，路径不能含空格，服务用户需有读取权限。

1. 确认没有正在执行或准备的任务。检查
   `systemctl cat custom-benchmark-runtime custom-benchmark-router`，确认两个服务使用
   `python -m custom_benchmark.services.runtime` 和 `python -m custom_benchmark.services.router`。
2. 在解压目录创建 `candidate.env`，写入探测成功后打印的三行配置。再在该目录执行下列命令。
   若已有同名覆盖文件，先检查旧配置。

```bash
set -eu
test -f candidate.env
grep -qx CUSTOM_BENCHMARK_WORKER_MODE=shared candidate.env
for svc in custom-benchmark-runtime custom-benchmark-router; do
  test ! -e "/etc/systemd/system/$svc.service.d/90-custom-shared.conf"
done
for svc in custom-benchmark-runtime custom-benchmark-router; do
  dir="/etc/systemd/system/$svc.service.d"
  sudo mkdir -p "$dir"
  {
    printf '[Service]\nEnvironment=PYTHONPATH=%s/src\n' "$PWD"
    if [ "$svc" = custom-benchmark-runtime ]; then
      printf 'EnvironmentFile=%s/candidate.env\n' "$PWD"
    fi
  } | sudo tee "$dir/90-custom-shared.conf" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl restart custom-benchmark-runtime custom-benchmark-router
systemctl is-active custom-benchmark-runtime custom-benchmark-router
```

3. 先跑同卡两局，确认只出现一个 `custom10-shared-gpu-N`，两局独立推进、分别回传。
   对照独立模式核对画面、得分、内存峰值和耗时，再增加并发。
4. 回退前停止派单并等工位释放，将自建工位调零，确认共享容器退出。
   仅移除本次新增的两个覆盖文件，再重载并重启。

```bash
sudo rm /etc/systemd/system/custom-benchmark-{runtime,router}.service.d/90-custom-shared.conf
sudo systemctl daemon-reload
sudo systemctl restart custom-benchmark-runtime custom-benchmark-router
```

## 运行边界

- 默认 independent。shared 模式每卡按需启动一个容器和一个 Isaac 进程，空闲约 300 秒后回收。
  策略通信和录像按局并行。物理、相机调用在主线程串行，重置、渲染或驱动故障仍可能影响同卡工位。
- 空卡短暂收集同时到达的任务。求解器和背景兼容的布局一起加载。
  热复用要求场景资产、标签等匹配，恢复姿态并清理任务状态。需换资产时等同卡清空。
  只取消单局时保护其他工位，无法确认清理则保留异常状态。
- 共享进程使用可信自建后端，按局分开策略会话和输出目录。进程或 GPU 崩溃会影响同卡多局。
- 两种模式都默认每卡最多 2 局、全机最多 8 局，启动预算每局 16384 MiB，主机预留 32768 MiB。
  可在 runtime.env 调整，变量见 deploy/runtime.env.example。该预算用于决定能否启动，
  实际占用取决于场景和其他用户，运行中没有硬性内存上限。
- 控制台展示主机余量及容器内存。每局目录 memory.json 保存采样值。共享模式的峰值属于整个容器，
  多个工位不能相加。缺少 cgroup 访问权限或采样不足时数值可能为空。
