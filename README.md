# PyStar

## v0.2.0 正式版

v0.2.0 固定 XT16MB 与 XT18ME 当前共用的 PyStar 引擎源码。两个数据集共用
预处理、配准、寻点、信号提取与解码五阶段；数据路径、normalization scope、
码本和外围适配分别配置，不在引擎中内置站点专用绝对路径。

包元数据要求 Python >=3.10；现用 `pystar` pixi 环境固定 Python 3.11，未验证 Python 3.10 运行。

固定版本安装：

```bash
pip install "pystar @ git+https://github.com/1508324011/Pystar.git@v0.2.0"
```

本次固定现用源码，未重跑功能测试或生产数据。

PyStar 是一个面向空间转录组图像处理的 Python 管道，覆盖从原始显微镜图像到解码结果的主要处理链路。当前默认入口仍以 **Python-native PyStar 流程** 为主线；仓库中同时保留 MATLAB 兼容/提供者相关实现。MATLAB provider 可以通过 PyStar 调用，并可在 runtime manifest、transform artifact、sidecar、scope metadata 与 schema 合同全部验证通过时参与 release-valid `image_warp` 工作流。

## 当前支持状态

### 受支持

- Python-native PyStar 预处理、配准、Spot finding、信号提取与解码流程
- 当前推荐的 native spot finding baseline（`algorithm: peak_local_max`）
- 本次同步纳入的非 MATLAB 运行时改进
- 以 `config/experiment_config.yaml` 为示例入口、在本仓库内运行的 Python 管道
- 基于合同验证的 MATLAB provider 路线：当 MATLAB runtime manifest、entrypoint、transform manifest、适用轮次的 `flow_3d` sidecar、field semantics、scope metadata 与 spot/intensity schema 均通过 fail-loud 校验时，MATLAB preprocessing/registration/spot finding/extraction 可用于 release-valid `image_warp` provenance。

### 仍需注意

- Python-native 示例仍是默认入口；MATLAB-backed 路线需要用户显式配置 `provider: matlab` 并准备可用的 MATLAB Engine 与仓库内 runtime 资源。
- `coordinate_mapping` 仍是 legacy diagnostic 路线，不随 MATLAB provider 的 `image_warp` 合同提升而变成 release-valid。
- MATLAB provider 不做静默 fallback：MATLAB runtime、entrypoint、sidecar 或输出 schema 不满足合同时会直接失败，而不是自动回退到 native provider。
- Transform manifest 的每个轮次都必须持久化有限的三分量 `global_shift_3d`。只有采用局部稠密配准时才写 `flow_3d` sidecar；非参考轮通常必须提供该 sidecar。显式 `registration_status: skipped_low_global_corr`（未运行 local）或 `registration_status: rejected_worse_local_corr`（local 相关性变差而丢弃）的轮次，搭配 `application_policy: global_only` 时只回放全局位移、不加载被拒绝的局部 flow，并在 Gate 0 的 `accepted_global_only_rounds` 中单独记账。
- Transform manifest 是通过 `numpy.load(..., allow_pickle=True)` 加载的 Python-object `.npy`。因此输出/manifest 目录属于可信目录边界：只加载由本管道生成且由可信用户和进程控制的工件，不要加载来自不可信来源的 manifest。当前序列化格式在本次修复中保持不变。

> MATLAB 相关代码和 `matlab_runtime/` 资源保留在仓库中，目的是让开发、验证和兼容性工作保持可见。它们可以被 PyStar provider seam 调用；release-valid 与否由持久化 artifact 合同决定，而不是由 provider 名称本身决定。

## 安装

### 从源码安装（当前推荐）

```bash
git clone https://github.com/1508324011/pystar.git
cd pystar
pip install -e .
```

### 使用 pixi 环境

本仓库沿用旧版发布仓库布局，pixi manifest 位于 `env/pixi.toml`：

```bash
pixi install --manifest-path env/pixi.toml
pixi run --manifest-path env/pixi.toml -e pystar python -c "import pystar; print('ok')"
```

## 快速开始

### 1. 第一次运行前检查

- 示例配置：`config/experiment_config.yaml`
- MATLAB-provider parity 示例：`config/experiment_config_matlab_provider.yaml`（实验性；算法/provider/tiling 参数参照 2026-04-28 Experiment 1 MATLAB-provider as-run 配置，用于对齐 all-MATLAB/STATES 风格流程；release-valid 取决于 artifact 合同校验）
- 配置说明：`config/README.md`
- 当前示例配置默认走 **Python-native** 主线（`provider: native`）
- 当前示例使用 `pipeline.spot_finding.algorithm: peak_local_max`，参考阈值为 `threshold_rel: 0.1`
- 若你手动启用 MATLAB provider，请将其视为测试功能，而不是默认生产路径，并确认 MATLAB Engine、runtime manifest、entrypoint、适用的 transform sidecar 与 schema 合同都可用；MATLAB-provider 示例中的 local registration 使用 full-FOV 覆盖下的 4x4 subtile tiling。示例中的数据路径仍是发布站点占位路径，运行前必须按实际数据修改。

建议不要直接改仓库内的示例文件，而是复制一份自己的配置：

```bash
cp config/experiment_config.yaml my_config.yaml
```

运行前至少修改四类配置：原始数据路径、命名 sample 的 Position 列表、码本路径和输出路径。
同一输出目录只用于一次固定配置的运行；运行中不修改配置或原始输入，也不向同一输出目录重叠提交。
系统不生成配置摘要或做运行中配置版本比对。

sample 校准的临时 workspace 在 reducer 终态后由独立 `afterany` 清理作业回收，
覆盖 Python `finally` 无法执行的硬终止情形；清理提交失败会重试一次并停止后续 worker 提交。
若重试也失败，日志会标明需要手工清理的 sample 与 invocation。

```yaml
dataset:
  raw_data_path: "/path/to/raw_data"
  samples:
    sample_a:
      positions:
        - start: 1
          end: 3

codebook:
  gene_list: "/path/to/raw_data/genes.csv"

pipeline:
  output:
    directory: "/path/to/output_pystar"
```

`dataset.samples` 是必填配置。它是一个以 sample 名称为 key 的 mapping，每个 sample
必须有 `positions` 列表。列表元素只能是正数 numeric Position ID，或包含正数 `start`
和 `end` 的闭区间；例如：

```yaml
dataset:
  samples:
    sample_a:
      positions: [1, 7, {start: 9, end: 12}]
```

调度顺序是确定的：先按 YAML 中 `dataset.samples` 的声明顺序排列 sample，再按每个
sample 的 `positions` 声明顺序排列 Position。范围按升序展开，包含两端。Position ID
必须是 YAML numeric integer，不能写成字符串、浮点数或布尔值。配置字段使用
`position_id` 语义；已有下游 API、日志和 `Position{...}` 输出目录仍使用内部
`fov_id` 术语，但 `fov_id` 不是可配置字段。

默认示例的文件匹配模式是：

```yaml
filename_pattern: "round{round:03d}/Position{fov}/*_ch{ch}.tif"
```

因此原始图像目录应能匹配类似结构：

```text
/path/to/raw_data/
  round001/
    Position1/
      image_ch0.tif
      image_ch1.tif
      image_ch2.tif
      image_ch3.tif
  round002/
    Position1/
      image_ch0.tif
      image_ch1.tif
      image_ch2.tif
      image_ch3.tif
```

如果你的文件命名或目录层级不同，请先调整 `dataset.filename_pattern`，再运行 pipeline。

可以先只验证配置能被当前 PyStar schema 读取：

```bash
pixi run --manifest-path env/pixi.toml -e pystar \
  python -c "from pystar.infrastructure import load_config; cfg = load_config('my_config.yaml'); print([(task.sample_id, task.position_id) for task in cfg.dataset.sample_tasks[:5]])"
```

### 2. Sample preflight 与本地 smoke test

在启动 worker 前，先运行 sample preflight。它会按确定的 sample/Position 顺序解析
所选任务，并根据 `clip_percentile_normalize` 配置进入三种 preparation mode：

- 未配置 `clip_percentile_normalize`：只返回调度任务，不构造 `ImageLoader`，不展开 glob，
  不读取 TIFF，也不写 sample state。
- `scope: position`：不写 sample state；worker 会在处理当前 Position 时解析 raw 路径并
  计算该 Position 的 bounds。
- `scope: sample`：preflight 会解析 exact raw path、读取 TIFF，并写入 current
  `sample_shared/<sample_id>.json`。

完整配置的 preflight：

```bash
pixi run --manifest-path env/pixi.toml -e pystar \
  python scripts/preflight_samples.py --config my_config.yaml
```

只检查一个命名 sample：

```bash
pixi run --manifest-path env/pixi.toml -e pystar \
  python scripts/preflight_samples.py \
  --config my_config.yaml \
  --sample sample_a
```

`--sample` 会把 preflight 和后续 `task_id` 的范围限制为该 sample。未配置 sample-scope
normalization 时，preflight 只解析任务，不读取 raw TIFF，也不写 sample shared state。
配置 `scope: sample` 时，preflight 会重新生成所选 sample 的 current `sample_shared` JSON；
失败时返回非零状态。

启用 `clip_percentile_normalize` 时，raw TIFF 只接受 `uint8` 或 `uint16`，不接受
float dtype。该步骤必须是 `pipeline.preprocessing.sequence` 的第一步，并且只能使用
`provider: native`，不能和旧的 `clip_percentile` 或 `min_max_normalize` 同时配置：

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

`scope: position` 会在 worker 中为当前 Position 的每个 raw volume 计算 bounds。
`scope: sample` 会在 preflight 阶段按 sample 汇总同一 round/channel 的 raw histogram，
worker 只读取该 sample 的 bounds，绝不回退到 position scope。`min_percentile` 和
`max_percentile` 必须满足 `0 <= min_percentile < max_percentile <= 100`。归一化先把
输入裁剪到 `[lower, upper]`，再使用 `(value - lower) / (upper - lower)` 映射到
`[0, 1]`；因此当 `lower > 0` 时也必须先减去 lower，低于或等于 lower 的值为 0，
高于或等于 upper 的值为 1。

没有 SLURM 时，直接调用 worker 脚本跑一个 Position。`--task_id` 是所选调度列表的
1-based 索引，不是 Position ID；不指定 `--sample` 时它索引全部声明的 sample，指定
后只索引所选 sample：

```bash
pixi run --manifest-path env/pixi.toml -e pystar \
  python scripts/batch_pystar.py \
  --config my_config.yaml \
  --task_id 1 \
  --sample sample_a
```

例如以下配置的调度顺序是 `sample_a` 的 Position 7、9、12，再到 `sample_b` 的
Position 2：

```yaml
dataset:
  samples:
    sample_a:
      positions: [7, 9, 12]
    sample_b:
      positions: [2]
```

对应关系是：

```text
--sample sample_a --task_id 1 -> Position 7
--sample sample_a --task_id 2 -> Position 9
--sample sample_a --task_id 3 -> Position 12
--task_id 4 -> Position 2
```

在直接启动 worker 前，先生成一次共享 codebook debug CSV：

```bash
pixi run --manifest-path env/pixi.toml -e pystar \
  python scripts/preflight_codebook.py \
  --config my_config.yaml
```

该命令只会写入 `<pipeline.output.directory>/compiled_codebook_debug.csv`；FOV worker 不会在根目录或 `Position*/output_pystar/` 下生成副本。

### 3. Python API 方式运行完整单个 Position 流程

```python
from pystar.infrastructure import load_config
from pystar.preprocessing import DataSanitizer
from pystar.registration import RegistrationEngine
from pystar.spot_finding import SpotFinder
from pystar.mining import SignalMiner
from pystar.decoding import Decoder
cfg = load_config("my_config.yaml")

position_id = cfg.dataset.sample_tasks[0].position_id
fov_id = position_id

sanitizer = DataSanitizer(cfg)
sanitizer.sanitize_fov(fov_id)

reg_engine = RegistrationEngine(cfg)
reg_engine.register_fov(fov_id)

finder = SpotFinder(cfg)
finder.find_spots_in_fov(fov_id)

miner = SignalMiner(cfg)
miner.mine_fov(fov_id)

decoder = Decoder(cfg)
decoder.decode_fov(fov_id)
```

### 4. 使用 SLURM 批处理脚本

```bash
bash scripts/run_pystar.sh my_config.yaml
```

只提交一个命名 sample：

```bash
bash scripts/run_pystar.sh my_config.yaml --sample sample_a
```

登录节点只提交一个 preparation/controller 作业。它在计算节点中解析 sample calibration
plan，并执行 codebook preflight。`scope: sample` 时，controller 会先提交受 `afterok`
依赖保护的 per-sample calibration shard array 和 reducer，reducer 成功发布 current
`sample_shared` JSON 后再提交 `scripts/batch_pystar.py` worker array。`scope: none` 或
`scope: position` 时不会提交 calibration jobs，而是直接提交 worker array。逻辑
round/channel 排序已经在每个 worker 内完成，不会在登录节点读取 raw TIFF。

准备作业和 worker array 都使用 `env/pixi.toml` 环境。这是当前发布仓库布局下的集群批处理入口。

> `scripts/run_pystar.sh` 是 SLURM 模板，不是通用本地运行脚本。使用前请按你的集群修改 partition、qos、time、`Batch_FOV`、`CPUS_PER_FOV` 等资源设置。若你不在 SLURM 环境中，请直接使用上面的单 FOV smoke test 命令或 Python API。

## 仓库结构

```text
repo-root/
├── pystar/
│   ├── infrastructure.py
│   ├── io.py
│   ├── preprocessing.py
│   ├── registration.py
│   ├── spot_finding.py
│   ├── extraction_utils.py
│   ├── mining.py
│   ├── decoding.py
│   ├── visualization.py
│   ├── tiling.py
│   ├── matlab_engine_bootstrap.py
│   ├── matlab_preprocessing.py
│   ├── matlab_registration.py
│   ├── matlab_spot_finding.py
│   └── matlab_extraction.py
├── matlab_runtime/          # MATLAB provider 运行时资源（release 合同由 artifact 校验决定）
├── config/
├── scripts/
├── env/
├── notebooks/
├── sitecustomize.py         # 可选 MATLAB Engine 启动辅助（可用 PYSTAR_DISABLE_MATLAB_ENGINE_BOOTSTRAP=1 禁用）
├── pyproject.toml
├── README.md
└── CHANGELOG.md
```

## 依赖

核心运行依赖包括：

- numpy
- pandas
- scipy
- tifffile
- dask / distributed
- xarray
- scikit-image
- SimpleITK
- matplotlib / seaborn
- pydantic
- PyYAML
- opencv-python-headless

可选/按需依赖：

- cupy / dask-cuda（GPU 相关实验）
- spotiflow（特定 spot-finding 算法）
- MATLAB Engine for Python（仅在显式启用 MATLAB provider 时需要）

## MATLAB 相关说明

仓库内包含以下 MATLAB 相关资源：

- `pystar/matlab_*.py`
- `matlab_runtime/`
- `scripts/check_matlab_engine.py`
- `sitecustomize.py`

这些内容用于**开发、验证和兼容性工作**。当前发布说明下：

- 它们可以通过 PyStar provider seam 被调用
- 它们不是默认路径，需要显式配置 MATLAB provider
- 它们的 release-valid 状态由 runtime manifest、transform artifact、sidecar、field semantics、scope metadata 和 schema 合同决定
- 它们失败时应显式报错，而不是静默回退成 native 路径

## 许可证

本项目采用 MIT 许可证。详见 `LICENSE`。
