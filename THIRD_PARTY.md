# 第三方声明

## 视觉编码器

视觉塔和固定文本查询来自 Apple MobileCLIP2-S0。本项目对视觉塔进行了重参数化和 TorchScript 导出，对已保存的浮点权重做了精度压缩，移除了导出时写入的调试路径，并添加了独立训练的空间投影、距离和技能判别头。模型按 Apple 的研究模型协议提供，适用于协议规定的非商业研究用途。上游来源和模型文件指纹见 [权重来源](weights/vision/encoder.json)。[Apple 模型页](https://huggingface.co/apple/MobileCLIP2-S0) · [模型许可](licenses/LICENSE-MobileCLIP.txt) · [上游代码许可](licenses/LICENSE-MobileCLIP-code.txt)

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

## 文字识别

文字检测和识别模型来自 PaddleOCR，分别导出为计算图和压缩权重。模型来源、上游文件指纹及字符表保存在 [OCR 配置](weights/ocr/ocr.json)。[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [许可](licenses/LICENSE-PaddleOCR.txt)

## 本地图像处理

PNG 快速解码使用 Wuffs、libspng 和 libdeflate，libspng 的部分 SIMD 代码来自 libpng。仓库包含相应的许可证。[Wuffs](licenses/LICENSE-Wuffs.txt) · [libspng](licenses/LICENSE-libspng.txt) · [libpng](licenses/LICENSE-libpng.txt) · [libdeflate](licenses/LICENSE-libdeflate.txt)

## 训练数据与示例照片

目标空间与距离监督来自课程公开开发图像、SUN RGB-D 的目标框与三维位置，以及 LVIS 实例掩码。仓库随附动作头训练所用的数值特征。[SUN RGB-D](https://rgbd.cs.princeton.edu/) · [LVIS](https://www.lvisdataset.org/)

示例照片作者为 **thom gill**，来自 Open Images 收录的 Flickr 照片。仓库中的图像已裁剪、缩放并重新编码。采用 Creative Commons Attribution 2.0 Generic 许可。[原始照片](https://www.flickr.com/photos/hellethom/3585136316) · [照片许可](https://creativecommons.org/licenses/by/2.0/)
