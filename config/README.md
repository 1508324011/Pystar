# PyStar 配置说明

`experiment_config.yaml` 是当前发布仓库的示例入口。它采用当前开发工作区的可读版式：用分段标题组织模块、用行内列表表示短参数、并在关键参数旁直接写清楚可修改项和含义。`pipeline` 段已经同步到当前最接近 MATLAB/STATE 行为的 Python-native 参考参数。

`dataset.samples` 是当前唯一的 sample/Position 配置入口。配置加载使用同一个
`load_config()` schema，两个 shipped template 都可以直接通过该 loader 读取。

运行前通常只需要先改三类路径：

- `dataset.raw_data_path`：原始 TIFF 数据根目录。
- `codebook.gene_list`：基因表/码本 CSV。
- `pipeline.output.directory`：PyStar 输出目录。

本目录提供两个入口：

- `experiment_config.yaml`：默认 Python-native 示例，适合作为发布版主线入口。
- `experiment_config_matlab_provider.yaml`：MATLAB-provider parity 示例，保留同一数据/码本结构，但把 preprocessing、registration、spot finding 和 extraction 都切到 `provider: matlab`。算法/provider/tiling 参数参照 2026-04-28 Experiment 1 MATLAB-provider as-run 配置（Position1 gene-level Pearson 约 `0.9971`，gene-state Pearson 约 `0.9943`）；数据路径仍是发布示例路径，运行前需要改成自己的数据位置。

## `dataset`

- `raw_data_path`：原始输入根目录。所有原始图像路径都应从这里和 `filename_pattern` 推导，不要在代码里硬编码本地路径。
- `filename_pattern`：每张图像的相对路径模板，支持 `{round}`、`{fov}`、`{ch}` 占位符。
- `pixel_size_xy_nm` / `pixel_size_z_nm`：像素物理尺寸，用于记录显微镜几何信息。
- `dimensions`：单个 FOV 的体数据尺寸，当前 Leica 示例为 `z=42`、`height=2048`、`width=2048`。
- `io_chunk_size`：读写大图像时使用的 chunk 尺寸。
- `samples`：以命名 sample 为 key 的 mapping。每个 sample 必须提供 `positions` 列表，列表元素是正数 numeric Position ID，或包含正数 `start` 和 `end` 的闭区间。
- `samples` 的顺序是调度顺序的一部分：先按 sample 声明顺序，再按 `positions` 声明顺序；范围按升序展开并包含两端。Position ID 必须是 YAML integer，不能是字符串、浮点数或布尔值。
- 配置和调度使用 `position_id` 语义。现有下游 API、日志和 `Position{...}` 输出目录继续使用内部 `fov_id` 术语；`fov_id` 不是配置字段。
- `round_structure`：每轮可用 channel 列表。示例用 `1: [0, 1, 2, 3]` 这种逐轮展开写法，便于检查输入数据结构。
- `channel_roles`：每个 channel 的角色，`seq` 表示测序 channel，`anchor` 表示 anchor channel。

最小 sample 配置形状如下：

```yaml
dataset:
  samples:
    sample_a:
      positions: [1, 7, {start: 9, end: 12}]
```

运行 worker 前先执行 `scripts/preflight_samples.py`。它按所选 sample 解析调度任务，
并根据 `clip_percentile_normalize` 配置选择 preparation mode：

- 未配置 `clip_percentile_normalize`：只返回任务，不构造 `ImageLoader`、不展开 glob、
  不读 TIFF，也不写 sample state。
- `scope: position`：不写 sample state；worker 会在处理当前 Position 时解析 raw 路径并
  计算该 Position 的 bounds。
- `scope: sample`：检查 raw TIFF，并写入 current `sample_shared/<sample_id>.json`。

```bash
python scripts/preflight_samples.py --config my_config.yaml
python scripts/preflight_samples.py --config my_config.yaml --sample sample_a
```

`--sample` 同时限制 preflight 和 worker 的任务索引。未配置 sample-scope normalization
时，preflight 只解析任务，不读取 raw TIFF，也不写 sample shared state。配置
`scope: sample` 时，preflight 会重新生成所选 sample 的 current `sample_shared` JSON。
直接执行上述命令时 preflight 在当前主机运行；`scripts/run_pystar.sh` 则只在登录节点
提交 preparation/controller 作业，由该计算节点作业解析 calibration plan、执行 codebook
preflight，并在 `scope: sample` 时提交 sample calibration shard/reducer jobs，成功发布
current `sample_shared` 后再以 `afterok` 依赖提交 worker array。这样需要 raw TIFF 扫描的
sample-scope calibration 不会在登录节点运行。

## `codebook`

- `gene_list`：基因/条码 CSV 路径。
- `channel_base_index`：码本中 channel 编码的起始编号。当前 Leica/STATE 相关数据使用 `1`。
- `encoding_tables`：碱基组合到 channel 的映射表。
- `topology.func`：条码拓扑变换函数，当前示例使用 `reverse_string`。
- `topology.structure`：各条码片段的长度、轮次、CSV 切片、anchor base 和编码表。
- `topology.physical_order`：物理读段顺序。

## `providers`

`providers.matlab` 记录 MATLAB provider seam 的 runtime 路径和入口函数。默认 pipeline 仍使用 `provider: native`；当用户显式选择 MATLAB provider 且 runtime manifest、entrypoint、transform artifact、适用轮次的 `flow_3d` sidecar、scope metadata 与 schema 合同都验证通过时，MATLAB provider 路线可以参与 release-valid `image_warp` provenance。

MATLAB provider 不做静默 fallback：MATLAB runtime、MATLAB Engine、entrypoint、sidecar 或输出 schema 不可用/不合法时应直接失败，而不是自动回退到 native provider。

`providers.matlab.shared_session` 是可选的 MATLAB Engine 复用配置，当前由 `scripts/batch_pystar.py` 使用：

- `enabled`：默认 `false`，保持旧的每个 MATLAB backend 自管 Engine 生命周期。设为 `true` 后，批处理会创建一个显式共享 owner，并把同一个 owner 注入 preprocessing、registration、spot finding 和 extraction。
- `name`：可填具体共享 session 名；为 `null` 时自动生成 `pystar_{config_stem}_{run_id}`。Slurm array 任务使用 `slurm_{SLURM_JOB_ID}_{SLURM_ARRAY_TASK_ID}` 作为 `run_id`，普通进程使用 `pid_{os.getpid()}`，避免同一 YAML 的并行 worker 误连同一个 MATLAB session。
- `lifetime`：`run` 或 `fov`，默认 `run`。当前批处理 worker 一次处理一个 FOV，因此两者都在该 worker 边界释放 PyStar-owned session；`fov` 保留给隔离/调试。
- `health_check_timeout_s`：共享 session attach/start 后的健康检查超时。

共享 session 只按确定名称连接：不会调用未命名 `connect_matlab()`，不会连接“第一个可用 session”，健康检查或 sentinel 身份不匹配时会 fail loudly，也不会静默启动替代 session 或回退到 native provider。

## `pipeline`

- `scope_mode: full_fov`：以完整 FOV 为处理单位，保持当前 Python-native 参考路径。
- `accelerator: cpu`：默认 CPU。GPU 相关路径仍是实验性能力。
- `field_semantics`：位移场语义记录。当前为 residual field，按 global 后 local 的顺序组合，状态仍标记为 provisional。

### `pipeline.preprocessing`

`sequence` 按顺序执行预处理步骤；预处理是 worker 的固定阶段，没有单独的 `enable` 开关。每种方法只接受其支持的参数名与合法值，
拼写错误（如把 Gaussian 的 `sigma` 写为 `sigam`）会在配置加载时失败，不会静默采用默认值。
Native 形态学参数为 `radius`、`downsample_factor`、`workers`；MATLAB 形态学参数为
`radius`、`height`，省略时使用 MATLAB morphology 配置。

支持的步骤：

- `none`：占位步骤，保持原始输入进入统一步骤链。
- `min_max_normalize`：强度归一化。
- `histogram_match` with `scope: inter_round`：跨 round 直方图匹配。
- `histogram_match` with `scope: intra_round`：round 内 channel 直方图匹配。
- `morpho_reconstruction_contrast`：形态学重建增强；当前参考参数为 `radius: 6`、`downsample_factor: 0.25`。
- `clip_percentile_normalize`：统一的 raw integer 百分位裁剪归一化。它必须是 `sequence` 第一步，且只能使用 `provider: native`；params 必须包含 `scope`、`min_percentile` 和 `max_percentile`。

该 normalizer 的 raw TIFF 只接受 `uint8` 或 `uint16`，不接受 float dtype。`scope: position`
在 worker 中为每个 Position 的 raw volume 计算 bounds；`scope: sample` 在 preflight 阶段为所选
sample 按 round/channel 生成共享 bounds，worker 缺少 sample context 时直接失败，不会
回退到 position scope。percentiles 必须满足 `0 <= min_percentile < max_percentile <= 100`。
计算出的 `lower` 和 `upper` 用于先裁剪，再按 `(value - lower) / (upper - lower)`
映射到 `[0, 1]`，所以 `lower > 0` 时也必须先减去 lower。

```yaml
pipeline:
  preprocessing:
    sequence:
      - method: "clip_percentile_normalize"
        provider: "native"
        params:
          scope: "sample"
          min_percentile: 0.1
          max_percentile: 99.9
```

默认每步 `provider: native`，对应纯 Python 实现。默认 native 示例显式设置 `native_volume_workers: 4`，这是 Stage33 FOV1 真实数据验证通过的 opt-in native FOV-volume 调度策略；如需最保守地复现历史串行行为，可改为 `1`。该值必须是正整数。只有在 inter-round / intra-round 参考图已经物化后，eligible volume 才会以有界 worker 数并行处理。该开关只改变调度，不改变 `histogram_match` 语义、clean TIFF 文件名或 production provenance schema。

`native_volume_workers: 4` 的证据边界：Stage33 在同一验证目录、同一 config、同一 FOV1 / rounds 1-11 / seq channels 0-2 范围下比较串行基线和 4-worker 候选，clean TIFF 数组逐像素一致（`max_abs_diff: 0`），preprocessing wall time 从约 56.25 min 缩短到约 16.59 min。该结论支持默认 native 示例启用 4-worker 策略，但不是 multi-FOV readiness 或所有硬件环境的通用性能声明；换数据集/机器时仍建议记录 paired wall-time/profile 和输出等价性。

### `pipeline.registration`

- `reference_round: 1`：配准参考 round。为保持 MATLAB/STATE parity，除非有新证据，不建议改动。
- `source.method: mip_all_channels`：使用指定测序 channel 的 MIP 作为配准源。
- `source.mip_channels`：参与 MIP 的 channel，当前为 `0, 1, 2`。
- `global`：全局 3D phase correlation，当前 `provider: native`。`params.max_shift_z_fraction: 0.10` 和 `params.max_shift_xy_fraction: 0.10` 为完整参考 clean FOV 的分轴位移比例上限，合法范围均为 `0 < fraction <= 1`，非法配置直接拒绝。
- `local`：局部 `demons_3d` refinement，当前 `num_iter: 50`、`smoothing_sigma: 1.0`。
- 默认 native 示例没有开启 local tiling；MATLAB-provider 示例显式开启 `local.params.demons_3d.use_tiling: true`、`sqrt_pieces: 4`、`tiling_layout_policy: matlab_subtile`，表示 full-FOV 覆盖下按 4x4 subtile 计算 local demons 后 stitch 回完整 flow。
- `guards.reject_if_correlation_worse: true`：local 候选的中心区域 2D MIP Pearson 相关性严格低于 global-only 时，拒绝 local field，只应用已计算的全局平移；相等时保留 local。`false` 不按该指标拒绝。该指标不直接决定整份工件的 release-valid 状态。此项会改变未来触发拒绝条件的运行结果，不追溯修改或否定既有产物。

全局位移由 native/MATLAB handler 返回后，在 Python 公共入口统一检查：`abs(dz)/Z > max_shift_z_fraction`、`abs(dy)/Y > max_shift_xy_fraction` 或 `abs(dx)/X > max_shift_xy_fraction` 任一成立即抛错，NaN/Inf 位移也抛错。相等允许，比例阈值不取整。`(Z, Y, X)` 只取 `scope_descriptor.full_volume_shape_zyx`，来自参考 clean volume 的完整 shape；不用降采样、tile 或 YAML dimensions。检查发生在 post-global warp/local 之前，沿用当前 Position worker 的异常退出路径，因此不再进入 spot finding、extraction、decoding，也不自动取消其他 Position。通过和失败均用现有日志报告 FOV、round、reference、provider、带符号 zyx 位移、完整尺寸、各轴百分比、限制和超限轴。此项只改变未来超限运行，不改动既有产物。

Transform manifest 的每个轮次都必须包含 shape 为 `(3,)` 且所有分量有限的 `global_shift_3d`。只有采用局部稠密配准时才写 `flow_3d` sidecar；非参考轮通常必须提供该 sidecar。两种显式 global-only 状态是全局相关性低而未运行 local 的 `skipped_low_global_corr`，以及 local 候选相关性变差而拒绝 local 的 `rejected_worse_local_corr`；都搭配 `application_policy: global_only`，只应用全局位移。Gate 0 将它们列入 `accepted_global_only_rounds`，并保持 `expected = delivered ∪ accepted_global_only ∪ missing` 的两两不相交账目。不会写入被拒绝的 flow sidecar。

Transform manifest 使用 `numpy.load(..., allow_pickle=True)` 读取 Python-object `.npy`，所以输出/manifest 目录必须作为可信目录边界管理。只加载由本管道生成且由可信用户和进程控制的工件；不得加载来自不可信来源的 manifest。本次修复不改变现有序列化格式。

### `pipeline.spot_finding`

- `algorithm: peak_local_max`：当前推荐的 native spot finding 算法入口。
- `provider: native`：默认走纯 Python spot finding。
- `reference_round: 1`：用于检测的 round，可以与 `registration.reference_round` 不同。
  不同时先把该轮次 clean 图像变换到配准参考网格，再送入 native 或 MATLAB 寻点器；
  最终 CSV 中的 `z, y, x` 始终处于配准参考坐标系。插值会改变峰值，整数图像重采样后
  裁剪、取整回原 dtype，以保留相对阈值的强度尺度。局部范围只在覆盖区域内检测。
- `method: per_channel_concat`：各 seq channel 独立找点，直接拼接候选表；不做跨通道最大强度/RMS 聚合，也不去重。同一物理位置可能出现多个 channel 的候选行。
- `peak_local_max.threshold_rel: 0.1`：当前参考阈值，与 MATLAB/STATE max3d 的 `intensity_threshold=0.1` 对齐。
- Native `peak_local_max.min_distance: 2`：平台质心之间的三维欧氏最小间距，单位为像素（正整数，不按物理体素尺寸缩放）。按平台最大强度降序保留，同强度按 z/y/x 升序；仅被保留的点抑制距离严格小于该值的候选，等于该值可共存。
- Native `exclude_border: true`：先剔除触及 Y/X 首尾各 `min_distance` 像素的整个平台，不排除 Z 首尾层；然后进行三维距离抑制。`false` 允许 Y/X 边界平台。平台坐标仍取几何中心，强度阈值仍使用严格大于比较。
- Notebook `detect_spots_max3d` 的 `min_dist` 使用相同间距规则，`exclude_border` 默认为 `true`。MATLAB provider 当前仅使用 `threshold_rel`，不使用上述两个空间参数。
- 注意：这些参数开始生效后，沿用旧 YAML 重跑 native 会改变候选点数和坐标列表；历史结果不会自动更新。
- `spotiflow` / `blob_dog`：备用算法参数，不是当前推荐参考路径。

### `pipeline.extraction`

- `method: box_sum`：以候选点附近 box 进行信号积分。
- `provider: native`：默认走纯 Python extraction。
- `integration_box: [3, 3, 3]`：积分窗口尺寸。
- `handle_out_of_bounds: pad_zero`：边界外按 0 padding。
- `transform_application_mode: image_warp`：使用图像 warp 后的体数据进行 extraction；这是当前参考路径。

### `pipeline.decoding`

- `quality_threshold: 0.5`：无量纲平均逐轮 `−log(归一化后最大通道值)` 质量分数的严格上界，只对有效且无平局的 spot 计算；值越小过滤越严格。默认 0.5 与原固定阈值相同。
- `gating_mode: pattern_first`：默认先进行 pattern gate，再判 codebook membership；`legacy_membership_first` 是另一种显式调用顺序。两者原已进入算法调用，默认不变。
- 不公开未进入主流程的规则、soft penalty、round/channel bias 和 weighted rescue 参数。

### `pipeline.output`

- `output.directory`：输出根目录。
- `output.save_qc_images`：是否保存 QC 图像；阶段统计和 provenance 不受该图像开关影响。不提供单独的 `pipeline.qc` 配置。

## MATLAB provider 状态

当前 PyStar 可以通过 MATLAB provider 调用 MATLAB-backed preprocessing/registration/spot finding/extraction seam；内部 benchmark 中，全 MATLAB-provider 路线已经能接近 STATE。这个能力仍处于测试阶段，不是默认生产路径，也不替代 Python-native 示例配置；release-valid 状态按 artifact 合同验证决定：provider 名称本身不会自动把 release contract 降级为 `debug_only`，但 runtime manifest、transform manifest、适用轮次的 `flow_3d` sidecar、field semantics、scope metadata、spot/intensity schema 任一不满足合同都会 fail loudly，`image_warp` 也仍要求 `release_gate.status == "valid"`。

如果需要复现实验性 all-MATLAB provider 路线，请从 `experiment_config_matlab_provider.yaml` 开始改路径。该示例的算法参数对齐 2026-04-28 Experiment 1 MATLAB-provider as-run 配置；它保留 `scope_mode: full_fov`，但 local registration 使用 MATLAB subtile 4x4 tiling；这和“只处理一个 tile_local”不同，输出仍覆盖完整 Position。`coordinate_mapping` 仍是 legacy diagnostic 路线，不随 MATLAB provider 的 `image_warp` 合同提升而变成 release-valid。
