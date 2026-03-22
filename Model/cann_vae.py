import torch
from Model.github_modules.util import instantiate_from_config
from Model.Resnet import ResnetDecoder, ResnetEncoder
from Model.types_ import *
from Model.ViT import ViT
from Model.VQ import (SequenceFSQ, SequenceFSQ_new, SequenceFSQ_old,
                      SequenceGaussianVectorQuantizer, SequenceVectorQuantizer)
from omegaconf import OmegaConf
from prettytable import PrettyTable
from taming.modules.discriminator.model import (NLayerDiscriminator,
                                                weights_init)
from taming.modules.losses.lpips import LPIPS
from taming.modules.losses.vqperceptual import (adopt_weight, hinge_d_loss,
                                                vanilla_d_loss)
from torch import nn
from torch.nn import functional as F


def count_parameters(model):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params


def create_model(config):
    if config.model_type == 'vit_bump':
        model = ViT_Bump(embedding_dim=config.embedding_dim,
                         num_embeddings=config.num_embeddings,
                         beta=config.beta,
                         img_height=config.img_height,
                         img_width=config.img_width,
                         dim=config.dim,
                         depth=config.depth,
                         p_in_encoder=config.p_in_encoder,
                         p_in_decoder=config.p_in_decoder,
                         compress_rate=config.compress_rate,
                         sigma=getattr(config, 'sigma', 0.01),  # 默认sigma=0.01
                         step=getattr(config, 'step', 8)  # 默认sigma=0.01
                         ).to(config.device)
    elif config.model_type == 'hybird_bump':
        model = Hybird_Bump(in_channels=3,
                            embedding_dim=config.embedding_dim,
                            num_embeddings=config.num_embeddings,
                            beta=config.beta,
                            residual_blocks=config.residual_blocks,
                            hidden_dims=config.hidden_dims,
                            img_height=config.img_height,
                            img_width=config.img_width,
                            sigma=getattr(config, 'sigma', 0.01)  # 默认sigma=0.01
                            ).to(config.device)
    elif config.model_type == 'resnet_bump':
        model = Resnet_Bump(in_channels=3,
                            embedding_dim=config.embedding_dim,
                            num_embeddings=config.num_embeddings,
                            beta=config.beta,
                            residual_blocks=config.residual_blocks,
                            hidden_dims=config.hidden_dims,
                            img_height=config.img_height,
                            img_width=config.img_width,
                            sigma=getattr(config, 'sigma', 0.01)  # 默认sigma=0.01
                            ).to(config.device)
    elif config.model_type == 'vit_fsq':
        model = Vit_FSQ(d_out=config.d_out,
                        beta=config.beta,
                        img_height=config.img_height,
                        img_width=config.img_width,
                        dim=config.dim,
                        depth=config.depth,
                        p_in_encoder=config.p_in_encoder,
                        device=config.device).to(config.device)
    elif config.model_type == 'vit_vq':
        model = ViT_VQ(embedding_dim=config.embedding_dim,
                       num_embeddings=config.num_embeddings,
                       beta=config.beta,
                       img_height=config.img_height,
                       img_width=config.img_width,
                       dim=config.dim,
                       depth=config.depth,
                       p_in_encoder=config.p_in_encoder,
                       p_in_decoder=config.p_in_decoder,
                       compress_rate=config.compress_rate,
                       ).to(config.device)
    elif config.model_type == 'resvit_fsq':
        dconfig = OmegaConf.load('./Model/github_modules/config_file/vae_kl_32_32_4.yaml')
        model = instantiate_from_config(dconfig.model).to(config.device)
    elif config.model_type == 'vit_fsq_gan':
        model = Vit_FSQ_gan(d_out=config.d_out,
                        beta=config.beta,
                        img_height=config.img_height,
                        img_width=config.img_width,
                        dim=config.dim,
                        depth=config.depth,
                        p_in_encoder=config.p_in_encoder,
                        device=config.device).to(config.device)
    count_parameters(model)
    print(next(model.parameters()).dtype)
    return model


class Resnet_Bump(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int, num_embeddings: int,
                 hidden_dims: List = None, beta: float = 0.1,
                 img_height: int = 32, img_width: int = 80,
                 residual_blocks: int = 6, sigma: float = 0.01, ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.img_height = img_height
        self.img_width = img_width
        self.beta = beta
        self.sigma = sigma

        self.resnet_encoder = ResnetEncoder(in_channels, hidden_dims, embedding_dim, residual_blocks)
        self.resnet_decoder = ResnetDecoder(embedding_dim, hidden_dims, residual_blocks)

        self.feature_height = img_height // (2 ** len(hidden_dims))
        self.feature_width = img_width // (2 ** len(hidden_dims))
        feature_dim = embedding_dim * self.feature_height * self.feature_width

        self.pre_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, feature_dim),
            nn.LeakyReLU(),
        )

        self.post_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, feature_dim),
            nn.LeakyReLU(),
        )

        self.vq_layer = SequenceGaussianVectorQuantizer(num_embeddings, embedding_dim, sigma)

    def encoder(self, x: Tensor) -> Tensor:
        B, S, C, H, W = x.shape
        x = x.view(-1, C, H, W)  # [B*S, C, H, W]
        x = self.resnet_encoder(x)  # [B*S, C2, H2, W2]
        _, C2, H2, W2 = x.shape
        res = self.pre_fc(x)
        res = res.view(-1, C2, H2, W2)
        x = x + res
        x = x.view(B, S, C2, H2, W2)  # [B, S, C2, H2, W2]
        return x

    def decoder(self, x: Tensor) -> Tensor:
        B, S, C2, H2, W2 = x.shape
        x = x.view(-1, C2, H2, W2)  # [B*S, C2, H2, W2]
        res = self.post_fc(x)
        res = res.view(-1, C2, H2, W2)
        x = x + res
        x = self.resnet_decoder(x)  # [B*S, C, H, W]
        _, C, H, W = x.shape
        x = x.view(B, S, C, H, W)  # [B, S, C, H, W]
        return x

    def forward(self, input: Tensor, label: Tensor) -> List[Tensor]:
        x = self.encoder(input)
        x_q, vq_loss = self.vq_layer(x, label)  # [B, S, C2, H2, W2]
        x = self.decoder(x_q)
        return [x, input, vq_loss]

    def loss_function(self, *args) -> dict:
        recons, input, vq_loss = args
        recons_loss = F.mse_loss(recons, input)
        loss = recons_loss + vq_loss * self.beta
        return {'loss': loss, 'Reconstruction_Loss': recons_loss, 'VQ_Loss': vq_loss}

    def generate(self, obs_init: Tensor, pos_init: Tensor, pos_new: Tensor) -> Tensor:
        x = self.encoder(obs_init)
        x_q = self.vq_layer.test_forward(x, pos_init, pos_new)
        x = self.decoder(x_q)
        return x


class Hybird_Bump(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int, num_embeddings: int,
                 hidden_dims: List = None, beta: float = 0.1,
                 img_height: int = 32, img_width: int = 80,
                 residual_blocks: int = 6, sigma: float = 0.01, ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.img_height = img_height
        self.img_width = img_width
        self.beta = beta
        self.sigma = sigma

        if hidden_dims is None:
            hidden_dims = [256, 256]

        self.feature_height = img_height // (2 ** len(hidden_dims))
        self.feature_width = img_width // (2 ** len(hidden_dims))

        self.resnet_encoder = ResnetEncoder(in_channels, hidden_dims, embedding_dim, residual_blocks)
        self.resnet_decoder = ResnetDecoder(embedding_dim, hidden_dims, residual_blocks)

        dim = 1024
        depth = 2
        p_in = 5

        mlp_dim = dim * 4
        dim_head = 64
        heads = dim // dim_head
        self.vit_encoder = ViT(image_size=(self.feature_height, self.feature_width), p_in=p_in, p_out=p_in,
                               dim=dim,
                               depth=depth, heads=heads, mlp_dim=mlp_dim,
                               dim_in=embedding_dim, dim_out=embedding_dim, dim_head=dim_head)

        self.vit_decoder = ViT(image_size=(self.feature_height, self.feature_width), p_in=p_in, p_out=p_in, dim=dim,
                               depth=depth, heads=heads, mlp_dim=mlp_dim,
                               dim_in=embedding_dim, dim_out=embedding_dim, dim_head=dim_head)

        self.vq_layer = SequenceGaussianVectorQuantizer(num_embeddings, embedding_dim, sigma)

    def encoder(self, x: Tensor) -> Tensor:
        B, S, C, H, W = x.shape
        x = x.view(-1, C, H, W)  # [B*S, C, H, W]
        x = self.resnet_encoder(x)  # [B*S, C2, H2, W2]
        x = self.vit_encoder(x)  # [B*S, C2, H2, W2]
        _, C2, H2, W2 = x.shape
        x = x.view(B, S, C2, H2, W2)  # [B, S, C2, H2, W2]
        return x

    def decoder(self, x: Tensor) -> Tensor:
        B, S, C2, H2, W2 = x.shape
        x = x.view(-1, C2, H2, W2)  # [B*S, C2, H2, W2]
        x = self.vit_decoder(x)  # [B*S, C2, H2, W2]
        x = self.resnet_decoder(x)  # [B*S, C, H, W]
        _, C, H, W = x.shape
        x = x.view(B, S, C, H, W)  # [B, S, C, H, W]
        return x

    def forward(self, input: Tensor, label: Tensor) -> List[Tensor]:
        x = self.encoder(input)
        x_q, vq_loss = self.vq_layer(x, label)  # [B, S, C2, H2, W2]
        x = self.decoder(x_q)
        return [x, input, vq_loss]

    def loss_function(self, *args) -> dict:
        recons, input, vq_loss = args
        recons_loss = F.mse_loss(recons, input)
        loss = recons_loss + vq_loss * self.beta
        return {'loss': loss, 'Reconstruction_Loss': recons_loss, 'VQ_Loss': vq_loss}

    def generate(self, obs_init: Tensor, pos_init: Tensor, pos_new: Tensor) -> Tensor:
        x = self.encoder(obs_init)
        x_q = self.vq_layer.test_forward(x, pos_init, pos_new)
        x = self.decoder(x_q)
        return x


class ViT_Bump(nn.Module):
    def __init__(self, embedding_dim: int, num_embeddings: int,
                 beta: float = 0.1,
                 img_height: int = 32, img_width: int = 80,
                 sigma: float = 0.01, dim=768,
                 depth=3,
                 p_in_encoder=8,
                 p_in_decoder=2, compress_rate=4, step=8):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.img_height = img_height
        self.img_width = img_width
        self.beta = beta
        self.sigma = sigma
        self.compress_rate = compress_rate

        mlp_dim = dim * 4
        dim_head = 64
        heads = dim // dim_head

        self.vit_encoder = ViT(image_size=(self.img_height, self.img_width),
                               p_in=p_in_encoder,
                               p_out=p_in_encoder // self.compress_rate,
                               dim=dim,
                               depth=depth, heads=heads, mlp_dim=mlp_dim,
                               dim_in=3, dim_out=embedding_dim, dim_head=dim_head)

        self.vit_decoder = nn.Sequential(
            ViT(image_size=(self.img_height // self.compress_rate, self.img_width // self.compress_rate),
                p_in=p_in_decoder,
                p_out=p_in_decoder * self.compress_rate,
                dim=dim,
                depth=depth, heads=heads, mlp_dim=mlp_dim,
                dim_in=embedding_dim, dim_out=3, dim_head=dim_head)
            , nn.Tanh())

        self.vq_layer = SequenceGaussianVectorQuantizer(num_embeddings, embedding_dim, sigma, step)

    def encoder(self, x: Tensor) -> Tensor:
        B, S, C, H, W = x.shape
        x = x.view(-1, C, H, W)  # [B*S, C, H, W]
        x = self.vit_encoder(x)  # [B*S, C2, H2, W2]
        _, C2, H2, W2 = x.shape
        x = x.view(B, S, C2, H2, W2)  # [B, S, C2, H2, W2]
        return x

    def decoder(self, x: Tensor) -> Tensor:
        B, S, C2, H2, W2 = x.shape
        x = x.view(-1, C2, H2, W2)  # [B*S, C2, H2, W2]
        x = self.vit_decoder(x)  # [B*S, C2, H2, W2]
        _, C, H, W = x.shape
        x = x.view(B, S, C, H, W)  # [B, S, C, H, W]
        return x

    def forward(self, input: Tensor, label: Tensor) -> List[Tensor]:
        x = self.encoder(input)
        x_q, vq_loss = self.vq_layer(x, label)  # [B, S, C2, H2, W2]
        x = self.decoder(x_q)
        return [x, input, vq_loss]

    def loss_function(self, *args) -> dict:
        recons, input, vq_loss = args
        recons_loss = F.mse_loss(recons, input)
        loss = recons_loss + vq_loss * self.beta
        return {'loss': loss, 'Reconstruction_Loss': recons_loss, 'VQ_Loss': vq_loss}

    def generate(self, obs_init: Tensor, pos_init: Tensor, pos_new: Tensor) -> Tensor:
        x = self.encoder(obs_init)
        x_q = self.vq_layer.test_forward(x, pos_init, pos_new)
        x = self.decoder(x_q)
        return x


class ViT_VQ(nn.Module):
    def __init__(self, embedding_dim: int, num_embeddings: int,
                 beta: float = 0.1,
                 img_height: int = 32, img_width: int = 80,
                 dim=768,
                 depth=3,
                 p_in_encoder=8,
                 p_in_decoder=2, compress_rate=4):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.img_height = img_height
        self.img_width = img_width
        self.beta = beta
        self.compress_rate = compress_rate

        mlp_dim = dim * 4
        dim_head = 64
        heads = dim // dim_head

        self.vit_encoder = ViT(image_size=(self.img_height, self.img_width),
                               p_in=p_in_encoder,
                               p_out=p_in_encoder // self.compress_rate,
                               dim=dim,
                               depth=depth, heads=heads, mlp_dim=mlp_dim,
                               dim_in=3, dim_out=embedding_dim, dim_head=dim_head)

        self.vit_decoder = ViT(image_size=(self.img_height // self.compress_rate, self.img_width // self.compress_rate),
                               p_in=p_in_decoder,
                               p_out=p_in_decoder * self.compress_rate,
                               dim=dim,
                               depth=depth, heads=heads, mlp_dim=mlp_dim,
                               dim_in=embedding_dim, dim_out=3, dim_head=dim_head)

        self.vq_layer = SequenceVectorQuantizer(num_embeddings, embedding_dim)

    def encoder(self, x: Tensor) -> Tensor:
        B, S, C, H, W = x.shape
        x = x.view(-1, C, H, W)  # [B*S, C, H, W]
        x = self.vit_encoder(x)  # [B*S, C2, H2, W2]
        _, C2, H2, W2 = x.shape
        x = x.view(B, S, C2, H2, W2)  # [B, S, C2, H2, W2]
        return x

    def decoder(self, x: Tensor) -> Tensor:
        B, S, C2, H2, W2 = x.shape
        x = x.view(-1, C2, H2, W2)  # [B*S, C2, H2, W2]
        x = self.vit_decoder(x)  # [B*S, C2, H2, W2]
        _, C, H, W = x.shape
        x = x.view(B, S, C, H, W)  # [B, S, C, H, W]
        return x

    def forward(self, input: Tensor, label: Tensor) -> List[Tensor]:
        x = self.encoder(input)
        x_q, vq_loss = self.vq_layer(x, label)  # [B, S, C2, H2, W2]
        x = self.decoder(x_q)
        return [x, input, vq_loss]

    def loss_function(self, *args) -> dict:
        recons, input, vq_loss = args
        recons_loss = F.mse_loss(recons, input)
        loss = recons_loss + vq_loss * self.beta
        return {'loss': loss, 'Reconstruction_Loss': recons_loss, 'VQ_Loss': vq_loss}

    def generate(self, obs_init: Tensor, pos_init: Tensor, pos_new: Tensor) -> Tensor:
        x = self.encoder(obs_init)
        x_q = self.vq_layer.test_forward(x, pos_init, pos_new)
        x = self.decoder(x_q)
        return x


class Vit_FSQ(nn.Module):
    def __init__(self, d_out: int,
                 beta: float = 0.1,
                 img_height: int = 224, img_width: int = 224,
                 dim=768,
                 depth=3,
                 p_in_encoder=8,
                 device='cpu',
                 use_temporal=True,
                 causal=True):
        super().__init__()

        self.d_out = d_out
        self.img_height = img_height
        self.img_width = img_width
        self.beta = beta
        self.use_temporal = use_temporal

        mlp_dim = dim * 4
        dim_head = 64
        heads = dim // dim_head
        
        # Update ViT encoder to support temporal sequences
        self.vit_encoder = ViT(image_size=(self.img_height, self.img_width), p_in=p_in_encoder, p_out=1,
                               dim=dim, depth=depth, heads=heads, mlp_dim=mlp_dim, dim_in=4, dim_out=d_out,
                               dim_head=dim_head, patch_in_out=(True, False), 
                               use_temporal=False, causal=True)

        self.vit_decoder = ViT(image_size=(self.img_height, self.img_width), p_in=p_in_encoder, p_out=p_in_encoder,
                               dim=dim, depth=depth, heads=heads, mlp_dim=mlp_dim, dim_in=d_out,
                               dim_out=4, dim_head=dim_head, patch_in_out=(False, True),
                               use_temporal=True, causal=False)
        num = img_height * img_width // (p_in_encoder) ** 2
        self.vq_layer = SequenceFSQ_new(num=num, d=d_out, a_dim=[num * d_out // 6] * 3, device=device)

    def encoder(self, x: Tensor) -> Tensor:
        # x: [B, S, C, H, W]
        x = self.vit_encoder(x)  # [B, S, num, d_out]
 
        return x

    def decoder(self, x: Tensor) -> Tensor:
        # x: [B, S, num, d_out]

        B, S, n_rot, _ = x.shape
        x = x.view(B, S, -1, self.d_out)
        x = self.vit_decoder(x)  # [B, S, C, H, W]


        return x

    def forward(self, input: Tensor, label: Tensor) -> List[Tensor]:
        x = self.encoder(input)
        x_q, vq_loss = self.vq_layer(x, label)  # [B, S, num, d_out]
        x_recon = self.decoder(x_q)
        return [x_recon, input, vq_loss]

    def loss_function(self, *args) -> dict:
        recons, input, vq_loss = args
        recons_loss = F.mse_loss(recons, input)
        loss = recons_loss + vq_loss * self.beta
        return {'loss': loss, 'Reconstruction_Loss': recons_loss, 'VQ_Loss': vq_loss}

    def generate(self, obs_init: Tensor, pos_init: Tensor, pos_new: Tensor) -> Tensor:
        x = self.encoder(obs_init)
        x_q = self.vq_layer.test_forward(x, pos_init, pos_new)
        x = self.decoder(x_q)
        return x

class Vit_FSQ_gan(nn.Module):
    def __init__(self, d_out: int,
                 beta: float = 0.1,
                 img_height: int = 32, img_width: int = 80,
                 dim=768,
                 depth=3,
                 p_in_encoder=8,
                 device='cpu',
                 disc_start=0,  # 判别器开始训练的步骤
                 disc_factor=1.0,  # 判别器损失权重因子
                 disc_weight=1.0,  # 判别器基础权重
                 perceptual_weight=1.0,  # 感知损失权重
                 use_actnorm=False,  # 是否使用ActNorm
                 disc_conditional=False,  # 条件判别器
                 disc_loss="hinge",  # 判别器损失类型
                 use_temporal=True,  # 是否使用时间注意力
                 causal=True):  # 是否使用因果掩码
        super().__init__()

        self.d_out = d_out
        self.img_height = img_height
        self.img_width = img_width
        self.beta = beta
        self.global_step = 0  # 添加全局步数跟踪
        self.use_temporal = use_temporal

        # ViT编码器和解码器配置
        mlp_dim = dim * 4
        dim_head = 64
        heads = dim // dim_head

        # Update ViT encoder/decoder to support temporal sequences
        self.vit_encoder = ViT(image_size=(self.img_height, self.img_width), p_in=p_in_encoder, p_out=1,
                               dim=dim, depth=depth, heads=heads, mlp_dim=mlp_dim, dim_in=3, dim_out=d_out,
                               dim_head=dim_head, patch_in_out=(True, False),
                               use_temporal=use_temporal, causal=causal)

        self.vit_decoder = ViT(image_size=(self.img_height, self.img_width), p_in=p_in_encoder, p_out=p_in_encoder,
                               dim=dim, depth=depth, heads=heads, mlp_dim=mlp_dim, dim_in=d_out,
                               dim_out=3, dim_head=dim_head, patch_in_out=(False, True),
                               use_temporal=use_temporal, causal=causal)
        
        num = img_height * img_width // (p_in_encoder) ** 2
        self.vq_layer = SequenceFSQ(num=num, d=d_out, a_dim=[num * d_out // 6] * 3, device=device)

        # 添加感知损失模块
        self.perceptual_loss = LPIPS().eval()
        self.perceptual_weight = perceptual_weight
        
        # 添加判别器模块
        self.discriminator = NLayerDiscriminator(input_nc=3,
                                              n_layers=3,
                                              use_actnorm=use_actnorm).apply(weights_init)
        self.discriminator_iter_start = disc_start
        
        # 判别器损失类型
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"未知的GAN损失类型 '{disc_loss}'")
            
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional
        # 输出日志变量
        self.logvar = nn.Parameter(torch.ones(size=()) * 0.0)

    def encoder(self, x: Tensor) -> Tensor:
        # x: [B, S, C, H, W]
        if self.use_temporal:
            # Process with temporal attention
            x = self.vit_encoder(x)  # [B, S, num, d_out]
        else:
            # Original frame-by-frame processing
            B, S, C, H, W = x.shape
            x = x.view(-1, C, H, W)  # [B*S, C, H, W]
            x = self.vit_encoder(x)  # [B*S, num, d_out]
            _, num, d_out = x.shape
            x = x.view(B, S, num, d_out)  # [B, S, num, d_out]
        return x

    def decoder(self, x: Tensor) -> Tensor:
        # x: [B, S, num, d_out]
        if self.use_temporal:
            # Process with temporal attention
            x = self.vit_decoder(x)  # [B, S, C, H, W]
        else:
            # Original frame-by-frame processing
            B, S, n_rot, _ = x.shape
            x = x.view(B * S, -1, self.d_out)
            x = self.vit_decoder(x)  # [B*S, C, H, W]
            _, C, H, W = x.shape
            x = x.view(B, S, C, H, W)  # [B, S, C, H, W]
        return x

    def forward(self, input: Tensor, label: Tensor) -> List[Tensor]:
        self.global_step += 1  # 更新全局步数
        x = self.encoder(input)
        x_q, vq_loss = self.vq_layer(x, label)  # [B, S, num, d_out]
        x_recon = self.decoder(x_q)
        return [x_recon, input, vq_loss]

    def get_last_layer(self):
        """获取解码器的最后一层权重，用于计算自适应权重"""
        # 根据ViT的结构，返回最后一层参数
        if self.vit_decoder.patch_in_out[1]:
            # 如果使用patch输出，返回from_patch_embedding中最后一个有参数的层
            if isinstance(self.vit_decoder.from_patch_embedding[-2], nn.Linear):
                #print('right')
                return self.vit_decoder.from_patch_embedding[-2]
            # 否则返回transformer的最后一层norm
            return self.vit_decoder.transformer.norm
        else:
            # 如果不使用patch输出，返回proj_out层
            return self.vit_decoder.proj_out

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """计算GAN损失的自适应权重"""
        if last_layer is None:
            last_layer = self.get_last_layer()

        # 使用提供的或获取的最后一层计算梯度
        nll_grads = torch.autograd.grad(nll_loss, last_layer.parameters(), retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer.parameters(), retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight

    def loss_function(self, *args, optimizer_idx=0, global_step=None, last_layer=None, split="train") -> dict:
        """
        增强版损失函数，包含L1损失、感知损失和GAN损失
        
        Args:
            *args: 模型输出的结果列表 [重建, 输入, vq_loss]
            optimizer_idx: 优化器索引，0表示生成器，1表示判别器
            global_step: 当前训练步数
            last_layer: 最后一层权重，用于计算自适应权重
            split: 数据集划分，"train"或"val"
            
        Returns:
            包含损失和日志信息的字典
        """
        recons, inputs, vq_loss = args
        
        if global_step is not None:
            self.global_step = global_step

        # 使用L1损失代替MSE损失作为基础重建损失
        rec_loss = torch.abs(inputs.contiguous() - recons.contiguous())
        
        # 添加感知损失
        if self.perceptual_weight > 0:
            # 需要调整形状以匹配LPIPS输入要求
            B, S, C, H, W = inputs.shape
            inputs_flat = inputs.view(-1, C, H, W)
            recons_flat = recons.view(-1, C, H, W)
            
            p_loss = self.perceptual_loss(inputs_flat.contiguous(), recons_flat.contiguous())
            # 重塑回原始形状并加权
            p_loss = p_loss.view(B, S).mean()
            rec_loss = rec_loss.mean() + self.perceptual_weight * p_loss
        else:
            p_loss = torch.tensor(0.0, device=rec_loss.device)
            rec_loss = rec_loss.mean()

        # 基础损失（NLL损失）= 重建损失
        nll_loss = rec_loss
        mse_loss = F.mse_loss(recons, inputs, reduction='mean')
        
        # 处理VQ损失
        vq_weighted_loss = vq_loss * self.beta
        
        # 根据优化器索引处理不同的损失计算
        if optimizer_idx == 0:
            # 生成器更新
            # 将图像重塑为批次形式以传递给判别器
            B, S, C, H, W = recons.shape
            recons_flat = recons.reshape(-1, C, H, W)
            
            # 生成器希望判别器将重建结果判断为真
            logits_fake = self.discriminator(recons_flat.contiguous())
            g_loss = -torch.mean(logits_fake)
            
            # 计算判别器损失的自适应权重
            if self.disc_factor > 0.0:
                try:
                    d_weight = self.calculate_adaptive_weight(nll_loss, g_loss)
                except RuntimeError:
                    d_weight = torch.tensor(0.0, device=nll_loss.device)
            else:
                d_weight = torch.tensor(0.0, device=nll_loss.device)
                
            # 判别器权重因子，根据训练步数调整
            disc_factor = adopt_weight(self.disc_factor, self.global_step, threshold=self.discriminator_iter_start)
            
            # 计算总损失
            loss = nll_loss + vq_weighted_loss + d_weight * disc_factor * g_loss
            
            # 记录日志
            log = {
                f"{split}/total_loss": loss.clone().detach().mean(),
                f"{split}/rec_loss": rec_loss.detach().mean(),
                f"{split}/vq_loss": vq_loss.detach().mean(),
                f"{split}/p_loss": p_loss.detach().mean() if isinstance(p_loss, torch.Tensor) else p_loss,
                f"{split}/d_weight": d_weight.detach(),
                f"{split}/disc_factor": torch.tensor(disc_factor),
                f"{split}/g_loss": g_loss.detach().mean(),
                f"{split}/mse_loss": mse_loss.detach().mean(),
            }
            return {'loss': loss, 'log': log, 'rec_loss': rec_loss, 'vq_loss':vq_loss, 'mse_loss': mse_loss}
            
        if optimizer_idx == 1:
            # 判别器更新
            # 将图像重塑为批次形式
            B, S, C, H, W = inputs.shape
            inputs_flat = inputs.reshape(-1, C, H, W)
            recons_flat = recons.reshape(-1, C, H, W).detach()  # 对于判别器更新，不计算重建的梯度
            
            # 计算真实图像和生成图像的判别器输出
            logits_real = self.discriminator(inputs_flat.contiguous().detach())
            logits_fake = self.discriminator(recons_flat.contiguous())
            
            # 判别器权重因子
            disc_factor = adopt_weight(self.disc_factor, self.global_step, threshold=self.discriminator_iter_start)
            
            # 计算判别器损失
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)
            
            # 记录日志
            log = {
                f"{split}/disc_loss": d_loss.clone().detach().mean(),
                f"{split}/logits_real": logits_real.detach().mean(),
                f"{split}/logits_fake": logits_fake.detach().mean()
            }
            return {'loss': d_loss, 'log': log}

    def generate(self, obs_init: Tensor, pos_init: Tensor, pos_new: Tensor) -> Tensor:
        """生成函数保持不变"""
        x = self.encoder(obs_init)
        x_q = self.vq_layer.test_forward(x, pos_init, pos_new)
        x = self.decoder(x_q)
        return x