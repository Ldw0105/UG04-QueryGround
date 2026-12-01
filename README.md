# UG04 QueryGround

输入一张机器人第一视角 RGB 图像、一条中文指令和当前任务进度，选择下一步可执行的技能。模型用 MobileCLIP 提取整图与局部视图特征，估计目标位置、距离及取景完整性。指令涉及文字时，模型还会结合 OCR 检测框与识别结果判断当前画面能否读清。推理所需的权重随仓库提供。

课程平台实测答对 **106/133** 题，Accuracy 为 **79.70%**，Macro-F1 为 **0.7972**，时延得分为 **39.112/40**，综合分为 **86.94**。[实验说明与计分规则](https://liminaleye.cn/assets/ug04.html)

## 运行示例

在项目根目录使用 Python 3.10+ 运行以下命令。模型支持 CPU 和 CUDA。Linux 上有可用的本地加速库时会自动启用，其他环境可使用 Pillow 处理图像。

```bash
python -m pip install -r requirements.txt
python solution.py examples/input.jsonl outputs/predictions.jsonl
```

输入 JSONL 每行包含一个样本。必填字段为 `id`、`instruction` 和 `image`，相对图像路径以 JSONL 所在目录为起点。`candidate_skills` 可使用技能 ID 列表或包含 `skill_id` 的对象列表。`task_state` 和 `task_progress` 可提供当前位置与已完成步骤。输出逐行保留原始 `id`，并附上一个 `skill_id`。[示例输入](examples/input.jsonl)

| 技能 ID | 下一步动作 |
| --- | --- |
| `search_target` | 搜索尚未定位的目标 |
| `approach_target` | 接近已经定位的目标 |
| `observe_target` | 调整视角，获得所需的观测 |
| `inspect_status` | 检查目标状态或布置 |
| `read_text` | 读取指定文字 |
| `record_evidence` | 拍摄并保存现场证据 |

## Python 接口

```python
import json
from pathlib import Path
from solution import load_model, predict

source = Path("examples/input.jsonl")
sample = json.loads(source.read_text(encoding="utf-8"))
sample["image"] = str(source.parent / sample["image"])
model = load_model()
print(predict(model, sample))
```

批量调用时复用同一个模型实例。评测平台从 ZIP 根目录的 `solution.py` 加载相同的两个函数。

## 评测与打包

从课程页面获取带标注的公开验证集，解压并保留 JSONL 与图像的相对位置。将下方的 `data/validation.jsonl` 替换为实际文件路径。

```bash
python -m pip install -r requirements-dev.txt
python -m tools.evaluate data/validation.jsonl outputs/evaluation
python -m tools.pack
```

评测工具记录逐题预测、Accuracy、Macro-F1、时延和峰值内存。打包命令生成可直接提交的 `dist/UG04-QueryGround.zip`。

## 工程目录

| 路径 | 内容 |
| --- | --- |
| [queryground/](queryground/) | 指令解析、视觉编码、区域定位、OCR 和动作选择 |
| [weights/](weights/) | 视觉编码器、OCR 及区域、距离和动作权重 |
| [runtime/](runtime/) · [native/](native/) | 可选的 PNG 解码与 CUDA 缩放加速组件和源码 |
| [training/](training/) | 动作分类头、目标空间投影和距离回归的训练代码 |
| [tools/](tools/) | 本地评测与可重复构建的提交包 |
| [examples/](examples/) | 可直接运行的单图样本 |

训练输入、复现命令和输出位置见 [训练说明](training/README.md)。模型、第三方代码与示例照片的来源和许可见 [第三方声明](THIRD_PARTY.md)。
