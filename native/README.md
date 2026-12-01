# 可选图像加速组件

`runtime/` 随附 Linux x86-64 PNG 解码器、CUDA PTX 和 GPU 机器码。推理时按文件格式和设备能力选择对应实现。Pillow 与 PyTorch 提供跨平台处理路径。

在 Linux 安装 C 编译器、zlib 和 libdeflate 的开发文件后，可在项目根目录重新构建两个 PNG 共享库。

```bash
cc -O3 -fPIC -shared native/png_decode.c -o runtime/ug04_png.so
cc -O3 -fPIC -shared native/rgb_inflate.c -ldeflate -lz -lm -o runtime/rgb_inflate.so
```

`resize_rgb.cu` 包含 CUDA 水平和垂直缩放内核。核函数的输入布局与 [GPU 调用代码](../queryground/gpu_views.py) 对应。Wuffs 和 libspng 源码保存在 `vendor/`。[第三方声明](../THIRD_PARTY.md)
