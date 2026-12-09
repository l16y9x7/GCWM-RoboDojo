# 2026-12-09 自建任务资产

本版资产目录为 `assets/releases/custom10-task-revision-20261209/Assets`，相对 63 的 `/data2/skylar/custom-benchmark`。十题共 96 份布局，包括新生成的 81 份程序化布局和 15 份餐具布局。格位复原增加一件桌上干扰物，订单卡保留物品和托盘的对应关系，搭架只保留底座、四根立柱和面板，装箱场景移除发货区。完整清单的 SHA256 在 `assets.json`。

## 上一版资产记录

# custom10 独立资产发布说明

## 本次候选版本

资产与验证数据的权威副本位于 63 的 `/data2/skylar/custom-benchmark`，代码位于 `/data3/CustomBenchmark`。本次扩展候选 release 为 `custom10-alltasks-20261208T081340Z`，目录：

```text
/data2/skylar/custom-benchmark/
├── assets/releases/custom10-v0.1.0/             # 已有独立基线，保留
├── assets/releases/custom10-alltasks-20261208T081340Z/
│   ├── Assets/                                # 候选运行资产，待验收发布
│   └── asset_manifest.json                    # 资产清单；最终 SHA256 待发布回执补齐
├── generated/                                 # 63 上生成工作目录
├── sources/                                   # 下载源包、来源及许可证记录
├── runtime/dependencies/                      # 独立 Isaac 扩展及材料缓存
├── validation/                                # 离线与真实物理验收报告
└── results/                                   # 用户实际评测输出
```

**最终资产已生成，新九任务的完整物理夹具验收已通过。** 在线基线已接入控制台并使用 GPU 3 的一个独立工位，用户已运行过任务 9。生成新的资产目录不等于更新在线工位；`assets.json`、任务 manifest、镜像和运行时配置必须在验收后作为同一版本发布。

运行时只挂载独立数据根下的 release、dependencies 和单次运行输出。原 RoboDojo 工程及原资产目录不作为运行时挂载或符号链接目标。新资产均在 63 生成，后续也继续放在此独立目录。

## 已确认的资产范围

| 项目 | 数量或范围 |
| --- | --- |
| 候选 release 文件 | 3,297 |
| 保持原字节内容的旧基线文件 | 255 |
| 新功能性程序化物体 | 576 |
| 布局文件合计 | 96 |
| 新增布局 | 9 个任务 × 3 个 seed × 3 个 layout = 81 |
| 保留的任务 9 布局 | 3 个 seed × 5 个 layout = 15 |
| 已通过依赖闭包的 USD 系列根文件 | 1,176 |

USD 根文件数量包含同一物体的不同 USD 表达文件，不等于独立物体数量。576 个新物体来自各任务/变体的生成定义，包含容器、盖、架体、托盘、记忆物体与订单卡、导轨与滑块、通孔板与销、置物架组件、封盒组件、比较分拣物体等。机器人、桌子、相机、房间和环境贴图沿用独立基线中的真实副本。

本次功能性资产使用独立的基本形状组成 compound 碰撞体，保留容器内腔、导轨入口、通孔、分格及组件间的真实空隙；视觉提示卡和目标区不作为实心碰撞物。它们不是把外观网格的整体包围盒当成物理碰撞体。已下载的参考源模型与本次实际生成资产分开登记，不能把“源模型已下载”视为“已进入评测运行”。

## 来源、许可与重建

每个生成物体目录包含 USD、几何/物理 metadata 和 provenance 记录；生成代码位于 `tools/build_remaining_assets.py`，任务定义位于 `src/custom_benchmark/tasks/`。生成定义记录源类型、单位、许可声明和定义 SHA256。基线导入资产保留原来源和许可证，不能因为生成代码采用 MIT 而改变导入资产的许可。

`asset_manifest.json` 记录发布文件路径、长度和 SHA256；运行依赖的清单独立位于 `runtime/dependencies/<dependency-release>/dependency_manifest.json`。候选 release 不隐含更换 SDK 依赖 release。实际选择以发布后的 `assets.json` 与依赖完整性回执为准。

在 63 的已验证 Isaac 依赖环境中，把新资产输出到新的工作目录：

```bash
python tools/build_remaining_assets.py \
  --base-assets /data2/skylar/custom-benchmark/assets/releases/custom10-v0.1.0/Assets \
  --output-assets /data2/skylar/custom-benchmark/generated/CANDIDATE/Assets
```

该命令生成新增九类任务资产和 81 份布局；发布流程还需保留、合并并核验基线依赖。不得把生成工作目录直接当成已验收的完整 release，不得就地覆盖在线 release。发布过程必须比对旧基线的 255 个文件，保留来源和完整性记录。

随后在独立镜像内执行依赖闭包校验：

```bash
python tools/assets_validate.py --assets /candidate/Assets \
  --report /validation/asset-closure.json --mdl-root <Isaac-SDK-material-root>
```

镜像 ID、代码文件 SHA256 与服务切换记录见独立数据根 deploy_staging/release-*/release.json 和 publish.json。最终 asset manifest SHA256 为 `36687d2efe933df5f7fc6bba985a2b0f2ade62dbb9e1d8157926fa3f3309bb06`。

## 物理验收边界

新九个任务全部 81 个布局已有离线生成、几何和评分检查。真实 Isaac 物理验收按每任务 seed 0 / layout 0 执行初始状态、正例与反例、接触和连续稳定性检查，并保存三个相机视角；详细进度和报告路径见 `VALIDATION.md`。九个任务的完整正反例均已通过，精确报告路径和 SHA256 已写入 manifest 与 validation/additional_tasks_20261208.json。

这些验收使用人工合成摆位及物理推进，**不执行真实策略，不调用 LLM，不创建控制台评测批次**。它们验证场景和评分，不代表策略完成任务。该限制不否认用户此前已通过控制台运行任务 9。部署仍限定独立 runtime 和 GPU 3 的一个工位；本次扩展不创建新的 GPU 池。

## 任务 9 基线与迁移记录

既有 `custom10-v0.1.0` release 包含任务 9 的叉、勺、盘、杯及 15 份布局，以及机器人、房间、桌面材质、相机、支架和环境光依赖。此前的材料归一化只修改独立副本中的两个相机/支架 USD：六处远程 MDL 改为 SDK 内置 OmniPBR 参数，断开两处源包缺失的作者机器法线纹理，并保留常量颜色。原文件、原 manifest、前后 SHA256 和记录保存在 `material_normalization/`；非材质几何与物理签名不变。

旧基线的 24 个 USD 阶段曾通过依赖闭包；本次新候选的对应数字为上述 1,176 个 USD 根文件，不能混用。任务 9 曾完成 seed 0 / layout 0 的 14 项独立物理检查，其余 14 布局是离线检查。Linux 重生成中 13 份布局 SHA 一致，另两份仅三处四元数末位浮点差异，最大绝对差 `1.1102230246251565e-16`；发布文件及其 SHA 保持不变。

历史镜像 `custom-benchmark:0.1.0-migration` 从锁定的 Isaac 依赖镜像迁移而来，构建时移除旧项目源码并把 editable SDK 移到 `/opt/custom-benchmark-sdk`。这不是从零重建 Isaac SDK；旧 conda 环境名称属于保留的依赖状态。本次最终镜像标签和不可变镜像 ID 记录在独立发布回执中，运行时继续不依赖旧源码或旧资产挂载。

最终置物架修订仅改变任务 7 的 153 个文件（36 个固定帽资产及 9 份任务定义）；其余 3,144 个文件字节一致。帽腔改为 20 mm，让帽底离上板保留 2 mm 净空，消除双重共面接触导致的抖动。修订写入新的不可变 release，旧 release 保留。评分阈值未放宽。
