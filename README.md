# GCQ

GCQ 是一个基于 PyTorch 的模型组件仓库，主要用于图像与序列表示学习中的向量量化建模。当前仓库聚焦于模型定义，包含高斯码本量化器、序列 VQ/FSQ 模块、VQ-VAE、Beta-VAE、ViT 模块以及 ResNet 编码器/解码器组件。

目前仓库只包含可复用的模型代码，不包含完整训练脚本、数据集、预训练权重或实验配置。

## 项目结构

```text
GCQ/
└── Model/
    ├── VQ.py                     # 序列向量量化器与 FSQ 变体
    ├── ViT.py                    # 支持时间注意力的 Vision Transformer 模块
    ├── Resnet.py                 # ResNet 风格编码器与解码器
    ├── cann_vae.py               # 组合式 VAE/VQ 模型与模型工厂函数
    ├── vq_vae.py                 # 标准 VQ-VAE 实现
    ├── beta_vae.py               # Beta-VAE 实现
    ├── base.py                   # VAE 抽象基类
    ├── types_.py                 # 共享类型定义
    └── github_modules/
        ├── attention.py          # 线性注意力辅助模块
        ├── encoder_decoder.py    # Autoencoder 编码器/解码器基础模块
        ├── vae.py                # AutoencoderKL 封装
        ├── util.py               # 基于配置的对象实例化工具
        └── config_file/          # Autoencoder 示例配置
```

## 核心模块

- `SequenceGaussianVectorQuantizer`：固定高斯码本的序列向量量化器，主要处理 `[B, S, D, H, W]` 形式的序列 latent。
- `SequenceVectorQuantizer`：可训练码本的序列向量量化器，支持基于标签的 codebook shift。
- `SequenceFSQ` / `SequenceFSQ_old` / `SequenceFSQ_new`：基于旋转与离散化设计的序列 FSQ 量化模块。
- `ViT`：Vision Transformer 模块，支持图像 patch 处理和可选时间维度注意力。
- `ResnetEncoder` / `ResnetDecoder`：用于图像重建模型的卷积编码器和解码器。
- `VQVAE` / `BetaVAE`：基础 VAE 系列模型，提供重建损失和 latent 正则项。
- `create_model`：位于 `Model/cann_vae.py`，可根据配置对象构建组合模型。

## 环境安装

克隆仓库：

```bash
git clone https://github.com/cleaner247/GCQ.git
cd GCQ
```

安装核心依赖：

```bash
pip install torch einops numpy omegaconf prettytable
```

如果使用 `Model/cann_vae.py` 中带 GAN 或感知损失的模型，例如 `Vit_FSQ_gan`，还需要安装 `taming-transformers` 相关依赖，因为代码中引用了 LPIPS、判别器和 VQ perceptual loss 工具。

## 基础用法

直接从 `Model/` 中导入模块：

```python
import torch
from Model.VQ import SequenceGaussianVectorQuantizer

quantizer = SequenceGaussianVectorQuantizer(
    num_embeddings=512,
    embedding_dim=64,
    sigma=0.01,
    step=8,
)

latents = torch.randn(2, 4, 64, 8, 8)   # [B, S, D, H, W]
labels = torch.zeros(2, 4, 4)           # [B, S, 4]

quantized, vq_loss = quantizer(latents, labels)
print(quantized.shape, vq_loss.item())
```

构建 VQ-VAE：

```python
import torch
from Model.vq_vae import VQVAE

model = VQVAE(
    in_channels=3,
    embedding_dim=64,
    num_embeddings=512,
    img_size=32,
)

x = torch.randn(4, 3, 32, 32)
recons, inputs, vq_loss = model(x)
loss_dict = model.loss_function(recons, inputs, vq_loss)
print(loss_dict)
```

## 基于配置创建模型

`Model/cann_vae.py` 提供了 `create_model(config)` 工厂函数。配置对象通常需要包含以下字段：

- `model_type`
- `embedding_dim`
- `num_embeddings`
- `beta`
- `img_height`
- `img_width`
- `dim`
- `depth`
- `p_in_encoder`
- `p_in_decoder`
- `compress_rate`
- `device`

当前支持的 `model_type` 包括：

- `vit_bump`
- `hybird_bump`
- `resnet_bump`
- `vit_fsq`
- `vit_vq`
- `resvit_fsq`
- `vit_fsq_gan`

## 张量形状约定

多数序列模型默认使用以下图像序列张量格式：

```text
[batch, sequence_length, channels_or_latent_dim, height, width]
```

序列量化器使用的标签张量通常为：

```text
[batch, sequence_length, 4]
```

使用具体模型时，请确保输入图像尺寸与 patch size、下采样倍率、latent 维度和量化器 reshape 逻辑兼容。

## 开发说明

- 当前仓库更接近模型组件快照，不是完整训练工程。
- 新增可复用模型代码建议放在 `Model/` 目录下。
- 实验脚本、checkpoint、日志、可视化结果和生成文件不建议混入源码目录。
- 新增模型类时，建议同步添加最小可运行示例或测试代码。

## License

当前仓库尚未包含 License 文件。如果后续需要公开分发或被其他项目复用，建议补充明确的开源许可证。
