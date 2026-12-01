# 训练任务头

在仓库根目录安装 `requirements-dev.txt`。所有训练命令默认把结果写入 `outputs/`。推理从仓库随附的 `weights/` 加载参数。

## 动作分类头

```bash
python -m training.fit_actions
```

命令使用 [data/action_features.npz](data/action_features.npz) 中的训练观测拟合多项逻辑回归和梯度提升树，再将两者的分数融合。每行含当前查询的 47 个视觉与任务特征、一个动作阶段标签、数据来源和匿名图像组。损失权重按来源、动作阶段和同一幅原图的重复次数计算。[routing.json](routing.json) 保存部署所用的融合阈值及目标类别。输出为 `outputs/training/actions.json`。

## 空间投影与距离回归

完整复算空间任务头需要 RGB 图像、人标框与距离，以及实例掩码特征。准备下列训练输入后，可一次运行编码、目标投影拟合和距离回归。

```bash
python -m training.fit_spatial data/spatial --stage all
```

| 文件 | 内容 |
| --- | --- |
| `views.json` | 逐视图标注列表。`image` 为相对本目录的图像路径，`crop` 为原图上的归一化裁剪框，`boxes` 为裁剪后目标类别与框，`negative` 为确认缺失的目标类别，`metric` 为可选的目标框与中心距离（米）。`source` 记录数据来源，`part` 标记训练、校准或测试。 |
| `course/images/` 与 `sun/` | 与清单路径对应的公开课程图像和 SUN RGB-D 图像。 |
| `instance_masks.npz` | LVIS 的 `names`、`grids`、`pooled`、`targets`、`split` 数组，用于训练目标空间投影。 |

编码步骤将特征写入 `outputs/spatial-cache/`。`--stage maps` 和 `--stage range` 可分别复用该缓存。产物为 `maps.npz`、`range.npz` 及对应的评估指标。`instance_masks.npz` 是项目从 LVIS 数据提取的数值特征。空间头复算需要单独准备上表所列的数据，本地项目附带的训练资料使用相同布局。骨干网络与 OCR 使用仓库随附的预训练权重。[数据与权重来源](../THIRD_PARTY.md)
