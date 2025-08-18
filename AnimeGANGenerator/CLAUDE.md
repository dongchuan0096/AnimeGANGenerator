# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

这是一个动漫头像生成器项目，使用 GAN（生成对抗网络）技术生成动漫风格的头像。项目包含两种主要的 GAN 实现：

1. **基础 DCGAN** - 传统的深度卷积生成对抗网络
2. **StyleGAN3** - NVIDIA 的高级生成对抗网络，支持更高质量和更稳定的生成

## 项目架构

### 主要目录结构

- **`data/faces/`** - 训练数据集，包含大量动漫头像图片
- **`arithmetic/`** - 核心算法实现
  - **`gan/`** - 基础 DCGAN 实现
    - **`model/`** - 生成器和判别器模型定义
  - **`stylegan3/`** - StyleGAN3 实现（包含完整训练和推理工具）
- **`training/`** - 训练相关的核心模块
  - **`networks_stylegan2.py`** - StyleGAN2 网络架构
  - **`networks_stylegan3.py`** - StyleGAN3 网络架构
  - **`training_loop.py`** - 主训练循环
  - **`loss.py`** - 损失函数实现
  - **`dataset.py`** - 数据集处理
- **`torch_utils/`** - PyTorch 相关工具和实用函数
- **`dnnlib/`** - 深度学习工具库
- **`web/`** - Web 服务接口
- **`model/`** - 训练好的模型存储目录

### 关键文件

- **`main.py`** - 主程序入口，启动 Flask Web 服务
- **`train_gan.py`** - 基础 DCGAN 训练脚本
- **`train_style.py`** - StyleGAN3 训练脚本（基于 NVIDIA 官方实现）
- **`dcgan_architecture_diagram.py`** - DCGAN 架构可视化

## 开发命令

### 训练模型

#### 基础 DCGAN 训练
```bash
python train_gan.py
```

#### StyleGAN3 训练
```bash
# 基础训练
python train_style.py --cfg=stylegan3-t --data=data/faces --gpus=1 --batch=4 --gamma=8.2 --outdir=training-runs

# 使用多GPU训练
python train_style.py --cfg=stylegan3-r --data=data/faces --gpus=4 --batch=32 --gamma=6.6 --mirror=1 --outdir=training-runs

# 恢复训练
python train_style.py --cfg=stylegan3-t --data=data/faces --gpus=1 --batch=4 --gamma=8.2 --resume=training-runs/00001-stylegan3-t-gpus1-batch4-gamma8.2/network-snapshot-000500.pkl --outdir=training-runs
```

### 运行 Web 服务
```bash
python main.py
```
服务将在 `http://localhost:7001` 启动

### 生成图像
```bash
# 使用基础 DCGAN 生成图像
python -c "from arithmetic.gan import generate; generate()"

# 使用 StyleGAN3 生成图像
python arithmetic/stylegan3/gen_images.py --outdir=generated_images --trunc=0.7 --seeds=0-10 --network=training-runs/00001-stylegan3-t-gpus1-batch4-gamma8.2/network-snapshot-000500.pkl
```

### Docker 部署
```bash
# 构建镜像
docker build -t anime-gan-generator .

# 运行容器
docker run -p 7001:7001 anime-gan-generator
```

## 关键配置参数

### DCGAN 配置 (train_gan.py:9-32)
- `image_size = 96` - 图片尺寸
- `batch_size = 256` - 批次大小
- `max_epoch = 1000` - 最大训练轮次
- `nz = 100` - 噪声维度
- `ngf = 64` - 生成器特征图数量
- `ndf = 64` - 判别器特征图数量

### StyleGAN3 配置选项
- `--cfg` - 配置类型：stylegan3-t, stylegan3-r, stylegan2
- `--gpus` - 使用的GPU数量
- `--batch` - 总批次大小
- `--gamma` - R1正则化权重
- `--kimg` - 训练持续时间（kimg）

## 模型生成逻辑

基础 DCGAN 的生成过程位于 `arithmetic/gan/__init__.py:17-56`：
1. 加载预训练的生成器和判别器模型
2. 生成随机噪声向量
3. 使用生成器生成图像
4. 通过判别器评分筛选最佳图像
5. 保存高质量图像到 `web/static/gan_img.png`

## 注意事项

1. **数据准备** - 确保训练数据位于 `data/faces/` 目录下
2. **GPU支持** - 项目支持GPU训练，如需CPU训练需要修改相关代码
3. **模型路径** - 预训练模型路径配置在 `arithmetic/gan/__init__.py:11-12`
4. **依赖安装** - 项目依赖PyTorch、torchvision等深度学习库

## Web 服务

项目提供基于Flask的Web服务，可通过API接口调用图像生成功能。服务端口为7001，生成结果保存在 `web/static/` 目录下。