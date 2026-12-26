# QueryGround-VLM：面向多场景巡检的多模态大模型视觉决策与跨站记忆系统

面向工业与室内多场景巡检任务，研发端到端多模态视觉决策与跨站记忆系统。系统基于 `Qwen3-VL-4B-Instruct` 底座，结合纯 PyTorch 4-bit 对称 15 级 LUT 量化与硬件自适应运行时，使智能体依据实时画面、中文指令与历史观测，自主完成目标搜寻、接近、视角微调、状态核验、文字读取、取证存档及跨点位历史回溯。

> **版本说明**：初始轻量版 `MobileCLIP` 方案（133 题闭卷多场景评测 `106/133`，综合得分 **`86.94/100`**，位列第 1 名）已完整保留在 Git 标签 [`v1.0-mobileclip`](https://github.com/Ldw0105/UG04-QueryGround/tree/v1.0-mobileclip)。

## 核心评测指标

| 评估维度 | 基线 / V5 对比 | V6 升级版结果 | 说明 |
| --- | ---: | ---: | --- |
| 跨场景严格盲测（LOSO，3 域 92 题） | 43.48%（40/92） | **91.30%（84/92）** | Macro-F1 **0.9135**，各类动作均衡 |
| 5 折分组交叉验证（GroupKFold） | — | **89.13%（82/92）** | Macro-F1 **0.8938** |
| 同指令纯换图防蒙题检验 | 0/11 | **8/11** | 指令不变仅换图，验证真实视觉决策 |
| 表征高斯噪声压力测试（`σ=0.015`，20 次） | — | **90.65% ± 0.87%** | 强扰动下稳定无明显退化 |
| 多站记忆与实体巡检自测（7 套件 26 项） | 61.5%（16/26） | **100.0%（26/26）** | 覆盖历史问答、位姿绑定、地图切换与微动指令 |
| 离线部署包体积 | 2.79 GiB（V5） | **1.88 GiB（-33%）** | 零外部量化依赖（无需 `bitsandbytes` / `peft`） |
| 消费级 8 GB 显卡显存 / 速度 | — | **2.74 GB / 2.25× 提速** | 高配服务器自动无损恢复原生 BF16（输出偏差 `<0.01`） |
| 初始版闭卷多场景评测（133 题） | — | **86.94/100（第 1 名）** | `106/133` 准确，见 [`v1.0-mobileclip`](https://github.com/Ldw0105/UG04-QueryGround/tree/v1.0-mobileclip) |

## 系统亮点

- **硬件自适应纯 PyTorch 量化运行时（`qwen_runtime.py`）**：采用全 4-bit 对称 15 级 LUT 量化（`K=7, group=64`, FP16 scale），离线容器零额外量化库依赖；在 8 GB 消费级显卡上在线反量化运行（峰值显存仅 ~2.74 GB），在高显存服务器（如 RTX A6000 48 GB）启动时自动单次查表还原原生 BF16 权重，数值等价性已验证（`max_diff < 1e-2`）。
- **低时延单次前向视觉决策（`solution.py`）**：按任务动态调整分辨率（读字 `768px` / 构图约束 `640px` / 常规 `512px`），通过轻量 Hook 仅抽取末 token 多层表征并配合预切片 4 行 `lm_head` 与青色画框边界提示，消除冗余自回归解码开销。
- **可校验跨站视觉记忆（`point_memory.py` & `mission.py`）**：强化 `task_id ↔ pose.frame_id ↔ saved_frame` 一一绑定与 SHA-256 / 作用域校验；引入双序 A/B 视觉对比去偏（VCD）、顺序对称多图检索、地图会话切换重定位闭环与合法微动参数生成。

## 仓库目录

| 路径 | 内容 |
| --- | --- |
| [`solution.py`](solution.py) | 133 题单帧视觉决策推理入口（`load_model()` / `predict()` 及双参数 CLI） |
| [`mission.py`](mission.py) | 200 组三站任务回放与实体巡检决策入口 |
| [`point_memory.py`](point_memory.py) | 跨站记忆模块（SHA-256 校验与位姿/图像强绑定） |
| [`qwen_runtime.py`](qwen_runtime.py) | 硬件自适应 Qwen3-VL 推理与纯 PyTorch 4-bit LUT 运行时 |
| [`affordance_head.npz`](affordance_head.npz) | 袋装多层跨模态视觉可供性对齐头（115 KB） |
| [`MODEL_SOURCE.json`](MODEL_SOURCE.json) | 底座模型来源、SHA-256 与量化规格声明 |
| [`models/`](models/) | 轻量 JSON / Jinja 模型与分词配置（大权重不入库，见下方复现说明） |
| [`scripts/`](scripts/) | 底座下载、4-bit LUT 量化、端到端验证、7 套件自测与打包脚本 |
| [`licenses/`](licenses/) | 底座模型许可证（Apache-2.0） |

## 环境与复现说明

因 `models/model.safetensors`（约 **2.20 GiB**）及大型词表文件（`tokenizer.json` / `vocab.json` / `merges.txt`）超出 GitHub 单文件 100 MB 限制，仓库仅提交全部源码、轻量对齐头（`affordance_head.npz`）、配置与复现脚本；评测数据集亦不包含在仓库中。

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 2. 下载底座并生成 4-bit LUT 量化权重

以下命令将从 ModelScope 拉取 `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` 至 `models_4b_raw/`，并导出纯 PyTorch 对称 15 级 LUT 权重与完整词表文件至 `models/`：

```bash
python scripts/download_qwen4b.py
python scripts/compress_qwen4b_v6.py --src models_4b_raw --dst models --mode all_u15
```

### 3. 运行推理

```bash
python solution.py <input.jsonl> <output.jsonl>
```

输出逐行保留输入 `id`，并返回一个合法技能 ID：`search_target`、`approach_target`、`observe_target`、`inspect_status`、`read_text` 或 `record_evidence`。

### 4. 校验与打包

在本地准备对应验证集目录 `data/val92/experiment4_combined_validation_92` 后，可一键执行端到端验证、7 套件跨站记忆自测与离线压缩包构建：

```bash
python scripts/verify_solution_v6.py
python scripts/test_replay_and_cockpit.py .
python scripts/package_v6.py
```

## 许可说明

底座模型 `Qwen3-VL-4B-Instruct` 遵循 Apache-2.0 协议，详见 [`licenses/Qwen-Apache-2.0.txt`](licenses/Qwen-Apache-2.0.txt)。
