import torch.nn as nn
from Model.github_modules.encoder_decoder import Encoder, Decoder
from Model.VQ import SequenceFSQ
from Model.types_ import *
import math
from torch.nn import functional as F
import torch

class AutoencoderKL(nn.Module):
    def __init__(self,
                 ddconfig,
                 embed_dim,
                 beta=1,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 ):
        super().__init__()
        self.beta = beta
        self.image_key = image_key
        self.encode = Encoder(**ddconfig)
        self.decode = Decoder(**ddconfig)
        self.embed_dim = embed_dim
        num =int((128 / 8) ** 2)
        self.vq_layer = SequenceFSQ(num=num, d=embed_dim, a_dim=[num * embed_dim // 6] * 3)

    def encoder(self, x: Tensor) -> Tensor:
        B, S, C, H, W = x.shape
        x = x.view(-1, C, H, W)  # [B*S, C, H, W]
        x = self.encode(x)  # [B*S, c2,h2,w2]
        _, C2, H2, W2 = x.shape
        x = x.view(B, S, C2, H2, W2).permute(0, 1, 3, 4, 2).reshape(B, S, H2 * W2, C2).contiguous()

        return x

    def decoder(self, x: Tensor) -> Tensor:
        B, S, n_rot, _ = x.shape
        #print(f"Decoder input shape: {x.shape}")
        H2 = W2 = int(math.sqrt(n_rot * 2 / self.embed_dim))
        x = x.view(B * S, self.embed_dim, H2, W2)
        x = self.decode(x)  # [B*S, C, H, W]
        _, C, H, W = x.shape
        x = x.view(B, S, C, H, W)  # [B, S, C, H, W]
        return x

    def forward(self, input: Tensor, label: Tensor) -> List[Tensor]:

        x = self.encoder(input)

        x_q, vq_loss = self.vq_layer(x, label)  # [B, S, n_rot, 2]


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