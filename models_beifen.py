# models.py
# MAE (ViT-B/16) encoder -> multi-scale features
# Integrated with DehazeFormer decoder (direction A)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.layers import trunc_normal_
from torch.nn.init import _calculate_fan_in_and_fan_out
from functools import partial
from timm.models.vision_transformer import PatchEmbed, Block

# NOTE: this file re-uses the full DehazeFormer decoder implementation you provided
# and a ViT-based MAE encoder adapted to export multi-scale feature maps.
# It implements MAE_DehazeFormer which replaces DehazeFormer encoder with a ViT-B/16 MAE
# encoder (no masking at inference/train-time) and maps multi-scale MAE features to
# DehazeFormer skip connections.

# If you already have util.pos_embed.get_2d_sincos_pos_embed in your repo (from MAE),
# this import will work. Otherwise provide a compatible implementation there.
try:
    from util.pos_embed import get_2d_sincos_pos_embed
except Exception:
    # Fallback minimal sin-cos pos embed if util not available (keeps compatibility)
    import numpy as _np


    def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
        """
        2D sine-cosine positional embedding for Vision Transformer.
        Supports 2D grid input.

        embed_dim: Êä³öÎ¬¶È
        grid_size: patch grid ´óÐ¡ (H=W=grid_size)
        cls_token: ÊÇ·ñÔÚ×îÇ°Ãæ¼Ó CLS token
        """

        # 1D pos embed for one dimension
        def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
            # pos: (num_positions,)
            omega = np.arange(embed_dim // 2, dtype=float)
            omega /= embed_dim / 2.
            omega = 1. / (10000 ** omega)
            pos = pos.reshape(-1)
            out = np.outer(pos, omega)  # (num_positions, embed_dim//2)
            emb_sin = np.sin(out)
            emb_cos = np.cos(out)
            emb = np.concatenate([emb_sin, emb_cos], axis=1)
            return emb  # shape: (num_positions, embed_dim)

        # ¹¹½¨Íø¸ñ
        grid_h = np.arange(grid_size, dtype=float)
        grid_w = np.arange(grid_size, dtype=float)
        grid = np.meshgrid(grid_w, grid_h)  # (2, H, W)
        grid = np.stack(grid, axis=-1)  # (H, W, 2)
        grid = grid.reshape(-1, 2)  # (num_patches, 2)

        # ¶ÔÃ¿¸öÎ¬¶È·Ö±ðÉú³É pos embed
        emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[:, 0])
        emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[:, 1])
        emb = np.concatenate([emb_h, emb_w], axis=1)  # (num_patches, embed_dim)

        if cls_token:
            cls = np.zeros([1, embed_dim], dtype=float)
            emb = np.vstack([cls, emb])  # (num_patches+1, embed_dim)
        return emb


    # ----------------------
    # MAE / ViT-B encoder
    # ----------------------
    class MAEEncoderViT(nn.Module):
        """ViT-style encoder (MAE-like) which can return multi-scale feature maps."""

        def __init__(self, img_size=224, patch_size=16, in_chans=3,
                     embed_dim=768, depth=12, num_heads=12,
                     mlp_ratio=4., norm_layer=nn.LayerNorm,
                 encoder_type="transformer"):
            self.encoder_type = encoder_type
            super().__init__()
            self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
            self.patch_size = patch_size
            self.img_size = img_size
            num_patches = self.patch_embed.num_patches
            print(f"num_patches: {num_patches}")

            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)
            print(f"pos_embed shape: {self.pos_embed.shape}")

            if self.encoder_type == "transformer":
                self.blocks = nn.ModuleList([
                    Block(embed_dim, num_heads, mlp_ratio,
                          qkv_bias=True, norm_layer=norm_layer)
                    for _ in range(depth)
                ])
            elif self.encoder_type == "mlp":
                self.blocks = nn.ModuleList([
                    TokenMLPBlock(embed_dim, mlp_ratio, norm_layer)
                    for _ in range(depth)
                ])
            elif self.encoder_type == "none":
                self.blocks = None

            self.norm = norm_layer(embed_dim)

            # initialize weights
            self._init_weights()

        def _init_weights(self):
            num_patches = self.patch_embed.num_patches
            grid_size = int(num_patches ** 0.5)
            embed_dim = self.pos_embed.shape[-1]

            pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=True)
            # pos_embed shape should be (num_patches+1, embed_dim)
            assert pos_embed.shape[0] == num_patches + 1, \
                f"pos_embed.shape[0] ({pos_embed.shape[0]}) != num_patches+1 ({num_patches + 1})"
            assert pos_embed.shape[1] == embed_dim, \
                f"pos_embed.shape[1] ({pos_embed.shape[1]}) != embed_dim ({embed_dim})"

            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
            torch.nn.init.normal_(self.cls_token, std=.02)

        def forward_tokens(self, x):
            x = self.patch_embed(x)
            x = x + self.pos_embed[:, 1:, :]
            return x

        def encode_no_mask(self, x):
            # encoder ±»½ûÓÃ£ºÖ±½Ó·µ»ØÍ¬³ß¶ÈÌØÕ÷£¨Ö±Á¬ÏûÈÚ£©
            if self.encoder_type == "none":
                x = self.patch_embed(x)
                x = x + self.pos_embed[:, 1:, :]

                f1 = x
                f2 = self.norm(x)
                f3 = self.norm(self.norm(x))

                return [f1, f2, f3]

            # ===== ÒÔÏÂÊÇ encoder ÆôÓÃµÄÕý³£Â·¾¶ =====
            intermediate_features = []

            if len(self.blocks) == 6:
                fetch_layers = [1, 3, 5]
            elif len(self.blocks) == 4:
                fetch_layers = [0, 1, 3]
            else:
                fetch_layers = [
                    len(self.blocks) // 4,
                    len(self.blocks) // 2,
                    len(self.blocks) - 1
                ]

            x = self.patch_embed(x)
            x = x + self.pos_embed[:, 1:, :]

            cls_tokens = self.cls_token + self.pos_embed[:, :1, :]
            cls_tokens = cls_tokens.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

            for i, blk in enumerate(self.blocks):
                x = blk(x)
                if i in fetch_layers:
                    intermediate_features.append(x[:, 1:, :])

            x = self.norm(x)
            return intermediate_features

        def encode_multiscale(self, img):
            B, _, H, W = img.shape
            # 1. ÄÃµ½Èý²ã²»Í¬Éî¶ÈµÄÌØÕ÷
            feats = self.encode_no_mask(img)

            # 2. ½« 1D Token ×ª»»Îª 2D ÌØÕ÷Í¼µÄ¸¨Öúº¯Êý
            def to_2d(tok):
                L = tok.shape[1]
                Hp = int(L ** 0.5)
                D = tok.shape[2]
                return tok.transpose(1, 2).contiguous().view(B, D, Hp, Hp)

            # ÕæÕýÒâÒåÉÏµÄ¶à³ß¶È£º
            # s1: Ç³²ãÌØÕ÷£¨Ï¸½Ú¶à£© -> Ó³Éäµ½½âÂëÆ÷×îºó¶Ë
            # s2: ÖÐ²ãÌØÕ÷
            # s3: Éî²ãÌØÕ÷£¨ÓïÒåÇ¿£© -> Ó³Éäµ½½âÂëÆ÷×îÉî´¦
            f_shallow = to_2d(feats[0])
            f_mid = to_2d(feats[1])
            f_deep = to_2d(feats[2])

            out = {
                's1': f_shallow,  # Ô­Ê¼·Ö±æÂÊµÄ 1/patch_size
                's2': f_mid,
                's3': f_deep
            }
            return out


# ----------------------
# DehazeFormer decoder (full original code pasted here)
# (Exact implementation you provided, unchanged)
# ----------------------

# --- Begin DehazeFormer code ---

# (We include the full DehazeFormer implementation you provided. For brevity in this
# message it is inserted verbatim into the file.)

# DehazeFormer implementation start

class RLN(nn.Module):
    r"""Revised LayerNorm"""
    repr = "RLN_dehaze"

    def __init__(self, dim, eps=1e-5, detach_grad=False):
        super(RLN, self).__init__()
        self.eps = eps
        self.detach_grad = detach_grad

        self.weight = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.bias = nn.Parameter(torch.zeros((1, dim, 1, 1)))

        self.meta1 = nn.Conv2d(1, dim, 1)
        self.meta2 = nn.Conv2d(1, dim, 1)

        trunc_normal_(self.meta1.weight, std=.02)
        nn.init.constant_(self.meta1.bias, 1)

        trunc_normal_(self.meta2.weight, std=.02)
        nn.init.constant_(self.meta2.bias, 0)

    def forward(self, input):
        mean = torch.mean(input, dim=(1, 2, 3), keepdim=True)
        std = torch.sqrt((input - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True) + self.eps)

        normalized_input = (input - mean) / std

        if self.detach_grad:
            rescale, rebias = self.meta1(std.detach()), self.meta2(mean.detach())
        else:
            rescale, rebias = self.meta1(std), self.meta2(mean)

        out = normalized_input * self.weight + self.bias
        return out, rescale, rebias


class Mlp_dehaze(nn.Module):
    def __init__(self, network_depth, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.network_depth = network_depth

        self.mlp = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, 1),
            nn.ReLU(True),
            nn.Conv2d(hidden_features, out_features, 1)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            gain = (8 * self.network_depth) ** (-1 / 4)
            fan_in, fan_out = _calculate_fan_in_and_fan_out(m.weight)
            std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
            trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.mlp(x)


# helpers

def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size ** 2, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


def get_relative_positions(window_size):
    coords_h = torch.arange(window_size)
    coords_w = torch.arange(window_size)

    coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
    coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
    relative_positions = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww

    relative_positions = relative_positions.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
    relative_positions_log = torch.sign(relative_positions) * torch.log(1. + relative_positions.abs())

    return relative_positions_log


class WindowAttention_dehaze(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        relative_positions = get_relative_positions(self.window_size)
        self.register_buffer("relative_positions", relative_positions)
        self.meta = nn.Sequential(
            nn.Linear(2, 256, bias=True),
            nn.ReLU(True),
            nn.Linear(256, num_heads, bias=True)
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv):
        B_, N, _ = qkv.shape

        qkv = qkv.reshape(B_, N, 3, self.num_heads, self.dim // self.num_heads).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.meta(self.relative_positions)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = self.softmax(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, self.dim)
        return x


class Attention_dehaze(nn.Module):
    def __init__(self, network_depth, dim, num_heads, window_size, shift_size, use_attn=False, conv_type=None):
        super().__init__()
        self.dim = dim
        self.head_dim = int(dim // num_heads)
        self.num_heads = num_heads

        self.window_size = window_size
        self.shift_size = shift_size

        self.network_depth = network_depth
        self.use_attn = use_attn
        self.conv_type = conv_type

        if self.conv_type == 'Conv':
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, padding_mode='reflect'),
                nn.ReLU(True),
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, padding_mode='reflect')
            )

        if self.conv_type == 'DWConv':
            self.conv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, padding_mode='reflect')

        if self.conv_type == 'DWConv' or self.use_attn:
            self.V = nn.Conv2d(dim, dim, 1)
            self.proj = nn.Conv2d(dim, dim, 1)

        if self.use_attn:
            self.QK = nn.Conv2d(dim, dim * 2, 1)
            self.attn = WindowAttention_dehaze(dim, window_size, num_heads)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            w_shape = m.weight.shape

            if w_shape[0] == self.dim * 2:  # QK
                fan_in, fan_out = _calculate_fan_in_and_fan_out(m.weight)
                std = math.sqrt(2.0 / float(fan_in + fan_out))
                trunc_normal_(m.weight, std=std)
            else:
                gain = (8 * self.network_depth) ** (-1 / 4)
                fan_in, fan_out = _calculate_fan_in_and_fan_out(m.weight)
                std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
                trunc_normal_(m.weight, std=std)

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def check_size(self, x, shift=False):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size

        if shift:
            x = F.pad(x, (self.shift_size, (self.window_size - self.shift_size + mod_pad_w) % self.window_size,
                          self.shift_size, (self.window_size - self.shift_size + mod_pad_h) % self.window_size),
                      mode='reflect')
        else:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward(self, X):
        B, C, H, W = X.shape

        if self.conv_type == 'DWConv' or self.use_attn:
            V = self.V(X)

        if self.use_attn:
            QK = self.QK(X)
            QKV = torch.cat([QK, V], dim=1)

            # shift
            shifted_QKV = self.check_size(QKV, self.shift_size > 0)
            Ht, Wt = shifted_QKV.shape[2:]

            # partition windows
            shifted_QKV = shifted_QKV.permute(0, 2, 3, 1)
            qkv = window_partition(shifted_QKV, self.window_size)  # nW*B, window_size**2, C

            attn_windows = self.attn(qkv)

            # merge windows
            shifted_out = window_reverse(attn_windows, self.window_size, Ht, Wt)  # B H' W' C

            # reverse cyclic shift
            out = shifted_out[:, self.shift_size:(self.shift_size + H), self.shift_size:(self.shift_size + W), :]
            attn_out = out.permute(0, 3, 1, 2)

            if self.conv_type in ['Conv', 'DWConv']:
                conv_out = self.conv(V)
                out = self.proj(conv_out + attn_out)
            else:
                out = self.proj(attn_out)

        else:
            if self.conv_type == 'Conv':
                out = self.conv(X)
            elif self.conv_type == 'DWConv':
                out = self.proj(self.conv(V))

        return out
#xiaorongshiyan
class TokenMLPBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm = norm_layer(dim)
        hidden_dim = int(dim * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        # x: (B, N, C)
        return x + self.mlp(self.norm(x))
#xiaorongshiyan
class TransformerBlock_dehaze(nn.Module):
    def __init__(self, network_depth, dim, num_heads, mlp_ratio=4.,
                 norm_layer=nn.LayerNorm, mlp_norm=False,
                 window_size=8, shift_size=0, use_attn=True, conv_type=None):
        super().__init__()
        self.use_attn = use_attn
        self.mlp_norm = mlp_norm

        self.norm1 = norm_layer(dim) if use_attn else nn.Identity()
        self.attn = Attention_dehaze(network_depth, dim, num_heads=num_heads, window_size=window_size,
                                     shift_size=shift_size, use_attn=use_attn, conv_type=conv_type)

        self.norm2 = norm_layer(dim) if use_attn and mlp_norm else nn.Identity()
        self.mlp = Mlp_dehaze(network_depth, dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x):
        identity = x
        if self.use_attn: x, rescale, rebias = self.norm1(x)
        x = self.attn(x)
        if self.use_attn: x = x * rescale + rebias
        x = identity + x

        identity = x
        if self.use_attn and self.mlp_norm: x, rescale, rebias = self.norm2(x)
        x = self.mlp(x)
        if self.use_attn and self.mlp_norm: x = x * rescale + rebias
        x = identity + x
        return x


class BasicLayer_dehaze(nn.Module):
    def __init__(self, network_depth, dim, depth, num_heads, mlp_ratio=4.,
                 norm_layer=nn.LayerNorm, window_size=8,
                 attn_ratio=0., attn_loc='last', conv_type=None):

        super().__init__()
        self.dim = dim
        self.depth = depth

        attn_depth = attn_ratio * depth

        if attn_loc == 'last':
            use_attns = [i >= depth - attn_depth for i in range(depth)]
        elif attn_loc == 'first':
            use_attns = [i < attn_depth for i in range(depth)]
        elif attn_loc == 'middle':
            use_attns = [i >= (depth - attn_depth) // 2 and i < (depth + attn_depth) // 2 for i in range(depth)]

        # build blocks
        self.blocks = nn.ModuleList([
            TransformerBlock_dehaze(network_depth=network_depth,
                                    dim=dim,
                                    num_heads=num_heads,
                                    mlp_ratio=mlp_ratio,
                                    norm_layer=norm_layer,
                                    window_size=window_size,
                                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                                    use_attn=use_attns[i], conv_type=conv_type)
            for i in range(depth)])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class PatchEmbed_dehaze(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = patch_size

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=patch_size,
                              padding=(kernel_size - patch_size + 1) // 2, padding_mode='reflect')

    def forward(self, x):
        x = self.proj(x)
        return x


class PatchUnEmbed_dehaze(nn.Module):
    def __init__(self, patch_size=4, out_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.out_chans = out_chans
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = 1

        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans * patch_size ** 2, kernel_size=kernel_size,
                      padding=kernel_size // 2, padding_mode='reflect'),
            nn.PixelShuffle(patch_size)
        )

    def forward(self, x):
        x = self.proj(x)
        return x


class SKFusion_dehaze(nn.Module):
    def __init__(self, dim, height=2, reduction=8):
        super(SKFusion_dehaze, self).__init__()

        self.height = height
        d = max(int(dim / reduction), 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, d, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(d, dim * height, 1, bias=False)
        )

        self.softmax = nn.Softmax(dim=1)

    def forward(self, in_feats):
        B, C, H, W = in_feats[0].shape

        in_feats = torch.cat(in_feats, dim=1)
        in_feats = in_feats.view(B, self.height, C, H, W)

        feats_sum = torch.sum(in_feats, dim=1)
        attn = self.mlp(self.avg_pool(feats_sum))
        attn = self.softmax(attn.view(B, self.height, C, 1, 1))

        out = torch.sum(in_feats * attn, dim=1)
        return out


class DehazeFormer(nn.Module):
    def __init__(self, in_chans=3, out_chans=4, window_size=8,
                 embed_dims=[24, 48, 96, 48, 24],
                 mlp_ratios=[2., 4., 4., 2., 2.],
                 depths=[16, 16, 16, 8, 8],
                 num_heads=[2, 4, 6, 1, 1],
                 attn_ratio=[1 / 4, 1 / 2, 3 / 4, 0, 0],
                 conv_type=['DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv'],
                 norm_layer=[RLN, RLN, RLN, RLN, RLN]):
        super(DehazeFormer, self).__init__()

        # setting
        self.patch_size = 4
        self.window_size = window_size
        self.mlp_ratios = mlp_ratios

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed_dehaze(
            patch_size=1, in_chans=in_chans, embed_dim=embed_dims[0], kernel_size=3)

        # backbone
        self.layer1 = BasicLayer_dehaze(network_depth=sum(depths), dim=embed_dims[0], depth=depths[0],
                                        num_heads=num_heads[0], mlp_ratio=mlp_ratios[0],
                                        norm_layer=norm_layer[0], window_size=window_size,
                                        attn_ratio=attn_ratio[0], attn_loc='last', conv_type=conv_type[0])

        self.patch_merge1 = PatchEmbed_dehaze(
            patch_size=2, in_chans=embed_dims[0], embed_dim=embed_dims[1])

        self.skip1 = nn.Conv2d(embed_dims[0], embed_dims[0], 1)

        self.layer2 = BasicLayer_dehaze(network_depth=sum(depths), dim=embed_dims[1], depth=depths[1],
                                        num_heads=num_heads[1], mlp_ratio=mlp_ratios[1],
                                        norm_layer=norm_layer[1], window_size=window_size,
                                        attn_ratio=attn_ratio[1], attn_loc='last', conv_type=conv_type[1])

        self.patch_merge2 = PatchEmbed_dehaze(
            patch_size=2, in_chans=embed_dims[1], embed_dim=embed_dims[2])

        self.skip2 = nn.Conv2d(embed_dims[1], embed_dims[1], 1)

        self.layer3 = BasicLayer_dehaze(network_depth=sum(depths), dim=embed_dims[2], depth=depths[2],
                                        num_heads=num_heads[2], mlp_ratio=mlp_ratios[2],
                                        norm_layer=norm_layer[2], window_size=window_size,
                                        attn_ratio=attn_ratio[2], attn_loc='last', conv_type=conv_type[2])

        self.patch_split1 = PatchUnEmbed_dehaze(
            patch_size=2, out_chans=embed_dims[3], embed_dim=embed_dims[2])

        assert embed_dims[1] == embed_dims[3]
        self.fusion1 = SKFusion_dehaze(embed_dims[3])

        self.layer4 = BasicLayer_dehaze(network_depth=sum(depths), dim=embed_dims[3], depth=depths[3],
                                        num_heads=num_heads[3], mlp_ratio=mlp_ratios[3],
                                        norm_layer=norm_layer[3], window_size=window_size,
                                        attn_ratio=attn_ratio[3], attn_loc='last', conv_type=conv_type[3])

        self.patch_split2 = PatchUnEmbed_dehaze(
            patch_size=2, out_chans=embed_dims[4], embed_dim=embed_dims[3])

        assert embed_dims[0] == embed_dims[4]
        self.fusion2 = SKFusion_dehaze(embed_dims[4])

        self.layer5 = BasicLayer_dehaze(network_depth=sum(depths), dim=embed_dims[4], depth=depths[4],
                                        num_heads=num_heads[4], mlp_ratio=mlp_ratios[4],
                                        norm_layer=norm_layer[4], window_size=window_size,
                                        attn_ratio=attn_ratio[4], attn_loc='last', conv_type=conv_type[4])

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed_dehaze(
            patch_size=1, out_chans=out_chans, embed_dim=embed_dims[4], kernel_size=3)

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        mod_pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.layer1(x)
        skip1 = x

        x = self.patch_merge1(x)
        x = self.layer2(x)
        skip2 = x

        x = self.patch_merge2(x)
        x = self.layer3(x)
        x = self.patch_split1(x)

        x = self.fusion1([x, self.skip2(skip2)]) + x
        x = self.layer4(x)
        x = self.patch_split2(x)

        x = self.fusion2([x, self.skip1(skip1)]) + x
        x = self.layer5(x)
        x = self.patch_unembed(x)
        return x

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        feat = self.forward_features(x)
        K, B = torch.split(feat, (1, 3), dim=1)

        x = K * x - B + x
        x = x[:, :, :H, :W]
        return x


# DehazeFormer implementation end

# ----------------------
# Wrapper to combine MAE encoder->multi-scale features with DehazeFormer decoder
# ----------------------

class MAE_DehazeFormer(nn.Module):
    def __init__(self, img_size=224, mae_patch=16,
                 mae_embed=768, mae_depth=12, mae_heads=12,
                 encoder_type="transformer",
                 dehaze_cfg=None):
        super().__init__()
        self.encoder_type = encoder_type
        # MAE encoder (ViT-B/16)
        self.mae = MAEEncoderViT(
            img_size=img_size,
            patch_size=mae_patch,
            embed_dim=mae_embed,
            depth=mae_depth,
            num_heads=mae_heads,
            encoder_type=encoder_type)

        # DehazeFormer decoder
        if dehaze_cfg is None:
            dehaze_cfg = dict(in_chans=3, out_chans=4,
                              embed_dims=[24, 48, 96, 48, 24])
        self.dehaze = DehazeFormer(in_chans=dehaze_cfg.get('in_chans', 3),
                                   out_chans=dehaze_cfg.get('out_chans', 4),
                                   embed_dims=dehaze_cfg.get('embed_dims', [24, 48, 96, 48, 24]))

        # Project MAE token feature channels (mae_embed) -> dehaze embed dims
        E0, E1, E2 = self.dehaze.layer1.dim, self.dehaze.layer2.dim, self.dehaze.layer3.dim
        # convs to convert MAE feature maps to decoder channel dims
        self.project_s1 = nn.Conv2d(mae_embed, E0, kernel_size=1)
        self.project_s2 = nn.Conv2d(mae_embed, E1, kernel_size=1)
        self.project_s3 = nn.Conv2d(mae_embed, E2, kernel_size=1)

        # small init
        nn.init.trunc_normal_(self.project_s1.weight, std=.02)
        nn.init.trunc_normal_(self.project_s2.weight, std=.02)
        nn.init.trunc_normal_(self.project_s3.weight, std=.02)
        if self.project_s1.bias is not None:
            nn.init.constant_(self.project_s1.bias, 0)
            nn.init.constant_(self.project_s2.bias, 0)
            nn.init.constant_(self.project_s3.bias, 0)

    def forward_features(self, x):
        B, C, H, W = x.shape

        # 1. ÌáÈ¡ÕæÕýµÄ¶àÉî¶ÈÌØÕ÷
        feats = self.mae.encode_multiscale(x)

        # 2. Í¶Ó°Í¨µÀÊý
        p1 = self.project_s1(feats['s1'])  # Ç³²ã
        p2 = self.project_s2(feats['s2'])  # ÖÐ²ã
        p3 = self.project_s3(feats['s3'])  # Éî²ã

        # 3. ½âÂëÆ÷¿ªÊ¼
        # ÖØÒª£º±£ÁôÔ­Ê¼Í¼ÏñµÄ embedding »ù´¡£¬¶ø²»ÊÇÍêÈ«Ìæ»»
        x_base = self.dehaze.patch_embed(x)

        # ÈÚºÏµÚÒ»²ã (MAEÇ³²ã + Ô­Ê¼ÊäÈë)
        x = x_base + F.interpolate(p1, size=x_base.shape[2:], mode='bilinear')
        x = self.dehaze.layer1(x)
        skip1 = x

        # ÈÚºÏµÚ¶þ²ã (MAEÖÐ²ã×¢Èë)
        x = self.dehaze.patch_merge1(x)
        x = self.dehaze.layer2(x)
        x = x + F.interpolate(p2, size=x.shape[2:], mode='bilinear')
        skip2 = x

        # ÈÚºÏµÚÈý²ã (MAEÉî²ã×¢Èë)
        x = self.dehaze.patch_merge2(x)
        x = x + F.interpolate(p3, size=x.shape[2:], mode='bilinear')
        x = self.dehaze.layer3(x)

        # --- ºóÃæ½øÈë DehazeFormer µÄ±ê×¼½âÂëÂß¼­ ---
        x = self.dehaze.patch_split1(x)
        x = self.dehaze.fusion1([x, self.dehaze.skip2(skip2)]) + x
        x = self.dehaze.layer4(x)

        x = self.dehaze.patch_split2(x)
        x = self.dehaze.fusion2([x, self.dehaze.skip1(skip1)]) + x
        x = self.dehaze.layer5(x)

        x = self.dehaze.patch_unembed(x)
        return x

    def forward(self, x):
        H, W = x.shape[2:]
        x_in = x
        x = self.dehaze.check_image_size(x)
        feat = self.forward_features(x)
        K, B = torch.split(feat, (1, 3), dim=1)
        out = K * x - B + x
        out = out[:, :, :H, :W]
        return out

    def forward_test(self, x):
        """ÓÃÓÚ¿ÉÊÓ»¯µÄÇ°Ïò½Ó¿Ú£¨Óë forward ÍêÈ«Ò»ÖÂ£©"""
        H, W = x.shape[2:]
        x_pad = self.dehaze.check_image_size(x)

        # 1. MAE ¶à³ß¶ÈÌØÕ÷
        feats = self.mae.encode_multiscale(x_pad)
        p1 = self.project_s1(feats['s1'])
        p2 = self.project_s2(feats['s2'])
        p3 = self.project_s3(feats['s3'])

        # 2. DehazeFormer Ç°Ïò£¨ÊÖ¶¯Õ¹¿ª£¬±£Ö¤Ò»ÖÂ£©
        x_base = self.dehaze.patch_embed(x_pad)

        x1 = x_base + F.interpolate(p1, size=x_base.shape[2:], mode='bilinear')
        x1 = self.dehaze.layer1(x1)
        skip1 = x1

        x2 = self.dehaze.patch_merge1(x1)
        x2 = self.dehaze.layer2(x2)
        x2 = x2 + F.interpolate(p2, size=x2.shape[2:], mode='bilinear')
        skip2 = x2

        x3 = self.dehaze.patch_merge2(x2)
        x3 = x3 + F.interpolate(p3, size=x3.shape[2:], mode='bilinear')
        x3 = self.dehaze.layer3(x3)

        x = self.dehaze.patch_split1(x3)
        x = self.dehaze.fusion1([x, self.dehaze.skip2(skip2)]) + x
        x = self.dehaze.layer4(x)

        x = self.dehaze.patch_split2(x)
        x = self.dehaze.fusion2([x, self.dehaze.skip1(skip1)]) + x
        x = self.dehaze.layer5(x)

        feat = self.dehaze.patch_unembed(x)
        K, B = torch.split(feat, (1, 3), dim=1)
        out = K * x_pad - B + x_pad
        out = out[:, :, :H, :W]

        return {
            'output': out.detach().cpu(),
            'p1': p1.detach().cpu(),
            'p2': p2.detach().cpu(),
            'p3': p3.detach().cpu(),
        }

# ----------------------
# Factory
# ----------------------

def get_model(img_size=256,
              mae_patch=8,
              mae_embed=384,
              mae_depth=8,
              mae_heads=6):
    return MAE_DehazeFormer(
        img_size=img_size,
        mae_patch=mae_patch,
        mae_embed=mae_embed,
        mae_depth=mae_depth,
        mae_heads=mae_heads
    )


if __name__ == '__main__':
    # simple smoke test
    m = get_model(img_size=224)
    x = torch.randn(1, 3, 224, 224)
    y = m(x)
    print('output shape:', y.shape)
