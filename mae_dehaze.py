"""
MAE + Dehaze Decoder + Mask-weighted Loss

Single-file runnable example for self-supervised dehazing on fire images.
Features:
 - Loads images and corresponding smoke/flame masks (aligned filenames).
 - MAE-style encoder (uses timm ViT if available) with random patch masking.
 - Optionally use smoke-aware masking (prefer masking patches inside smoke areas).
 - Lightweight conv decoder that upsamples patch tokens back to image.
 - Mask-weighted loss: strong identity constraint on flame regions, reconstruction loss focused on smoke regions.
 - Saves comparison images (input vs output) every N epochs.

Required packages: torch, torchvision, timm (recommended), pillow, numpy

Usage example:
 python mae_dehaze.py \
   --images_dir /path/to/images \
   --masks_dir /path/to/masks \
   --flame_masks_dir /path/to/flame_masks \
   --output_dir ./output \
   --epochs 100

This file is intended as a starting point and will need environment-specific tweaks.
"""

import os
import math
import random
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils

# Try to import timm for ViT. If not available, fallback to a tiny ViT-like encoder.
try:
    import timm
    _HAS_TIMM = True
except Exception:
    _HAS_TIMM = False


# ---------------------- Dataset ----------------------
class FireDehazeDataset(Dataset):
    """Loads images and masks. Masks paths must align by filename.

    images_dir/00000.png
    masks_dir/00000.png   # smoke mask (0/255)
    flame_masks_dir/00000.png  # flame mask (0/255)
    """
    def __init__(self, images_dir, masks_dir, flame_masks_dir, img_size=224, transforms=None):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir) if masks_dir is not None else None
        self.flame_masks_dir = Path(flame_masks_dir) if flame_masks_dir is not None else None
        self.files = sorted([p for p in self.images_dir.iterdir() if p.suffix.lower() in ['.png', '.jpg', '.jpeg']])
        self.img_size = img_size
        self.transforms = transforms if transforms is not None else transforms_default(img_size)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transforms(img)  # [C,H,W], float [0,1]

        if self.masks_dir is not None:
            smoke_path = self.masks_dir / img_path.name
            smoke = Image.open(smoke_path).convert('L')
            smoke = transforms.Resize(self.img_size)(smoke)
            smoke = transforms.ToTensor()(smoke)
            smoke = (smoke > 0.5).float()  # binary
        else:
            smoke = torch.zeros(1, self.img_size, self.img_size)

        if self.flame_masks_dir is not None:
            flame_path = self.flame_masks_dir / img_path.name
            flame = Image.open(flame_path).convert('L')
            flame = transforms.Resize(self.img_size)(flame)
            flame = transforms.ToTensor()(flame)
            flame = (flame > 0.5).float()
        else:
            flame = torch.zeros(1, self.img_size, self.img_size)

        return {
            'image': img,           # float [0,1]
            'smoke_mask': smoke,    # [1,H,W] binary
            'flame_mask': flame,    # [1,H,W] binary
            'fname': img_path.name
        }


def transforms_default(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


# ---------------------- Utilities: patchify / unpatchify ----------------------
# We'll reuse the standard patchify operations for ViT-like patching.

def patchify(imgs, patch_size):
    # imgs: (B, C, H, W)
    p = patch_size
    B, C, H, W = imgs.shape
    assert H % p == 0 and W % p == 0
    h = H // p
    w = W // p
    x = imgs.reshape(B, C, h, p, w, p)
    x = x.permute(0, 2, 4, 3, 5, 1)
    x = x.reshape(B, h * w, p * p * C)
    return x


def unpatchify(x, patch_size, H, W):
    # x: (B, N, p*p*C)
    p = patch_size
    B, N, dim = x.shape
    h = H // p
    w = W // p
    x = x.reshape(B, h, w, p, p, -1)
    x = x.permute(0, 5, 1, 3, 2, 4)
    x = x.reshape(B, -1, H, W)
    return x


# ---------------------- MAE Encoder Wrapper ----------------------
class MAEEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=768, vit_model_name='vit_base_patch16_224', skip_layers=None):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.skip_layers = skip_layers  # indices of transformer blocks to expose as skips

        if _HAS_TIMM:
            self.vit = timm.create_model(vit_model_name, pretrained=False)
            # typical attributes
            try:
                self.patch_embed = self.vit.patch_embed
                self.pos_embed = self.vit.pos_embed
                self.cls_token = self.vit.cls_token
                self.blocks = self.vit.blocks
                self.norm = getattr(self.vit, 'norm', None)
            except Exception:
                raise RuntimeError('timm ViT import error: unexpected model structure')
        else:
            from torch.nn import TransformerEncoder, TransformerEncoderLayer
            self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.pos_embed = nn.Parameter(torch.zeros(1, (img_size//patch_size)**2, embed_dim))
            encoder_layer = TransformerEncoderLayer(d_model=embed_dim, nhead=8)
            self.blocks = TransformerEncoder(encoder_layer, num_layers=6)
            self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, visible_mask=None):
        # x: [B,3,H,W]; visible_mask: (B,N) boolean
        B = x.shape[0]
        # patch embeddings
        if _HAS_TIMM:
            x_p = self.patch_embed(x)
            if x_p.ndim == 4:
                B, D, Hc, Wc = x_p.shape
                x_p = x_p.flatten(2).transpose(1, 2)
            pos = self.pos_embed
            if pos.shape[1] != x_p.shape[1]:
                pos = F.interpolate(pos.permute(0,2,1), size=x_p.shape[1]).permute(0,2,1)
            x_p = x_p + pos

            # iterate blocks and collect skip features
            skips = []
            x_tok = x_p
            for i, blk in enumerate(self.blocks):
                x_tok = blk(x_tok)
                if self.skip_layers is not None and i in self.skip_layers:
                    skips.append(x_tok)
            if self.norm is not None:
                x_tok = self.norm(x_tok)
            # x_tok is full-token encoding (B, N, D)
            # if visible_mask provided, also produce encoded visible tokens for MAE-style training
            if visible_mask is not None:
                # gather visible tokens
                enc_outs = []
                for b in range(B):
                    idx = visible_mask[b].nonzero(as_tuple=False).squeeze(1)
                    if idx.numel() == 0:
                        enc_outs.append(x_tok[b:b+1, :1, :])
                    else:
                        enc_outs.append(x_tok[b:b+1, idx, :])
                enc_out = torch.cat(enc_outs, dim=0)
            else:
                enc_out = x_tok
            return enc_out, x_p, skips
        else:
            x_p = self.patch_embed(x)
            B, D, Hc, Wc = x_p.shape
            x_p = x_p.flatten(2).transpose(1, 2)
            x_p = x_p + self.pos_embed
            # simple transformer: no per-block exposure in fallback; return full tokens
            x_tok = self.blocks(x_p)
            x_tok = self.norm(x_tok)
            return x_tok, x_p, []


class DehazeDecoder(nn.Module):
    """U-Net ·ç¸ñµÄÉÏ²ÉÑù½âÂëÆ÷£¬´ø skip connections.

    - Ö§³Ö´Ó encoder »ñÈ¡µÄ¶à¸ö skip tensors£¨Ã¿¸öÐÎ×´Îª B x N x D_skip£©
    - ½«Ã¿¸ö skip Í¶Ó°µ½ÏàÍ¬µÄÖÐ¼äÍ¨µÀÊý²¢ÓëÖ÷ token Í¶Ó°Æ´½Ó
    - ¶ÔÆ´½ÓÌØÕ÷½øÐÐ¾í»ý´¦ÀíÓëÉÏ²ÉÑù£¬»Ö¸´µ½Í¼Ïñ·Ö±æÂÊ
    """
    def __init__(self, img_size=224, patch_size=16, embed_dim=768, out_ch=3, mid_channels=256, skip_proj_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2
        self.h = img_size // patch_size
        self.w = self.h
        self.mid = mid_channels

        # main token projector
        self.project = nn.Linear(embed_dim, mid_channels)
        # per-skip projector
        self.skip_proj = nn.ModuleList([nn.Linear(embed_dim, skip_proj_dim) for _ in range(4)])

        # conv blocks after concatenation
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        total_in = mid_channels + 3 * skip_proj_dim  # allow up to 3 skips used (unused skips can be zeros)
        self.conv1 = conv_block(total_in, mid_channels)
        self.conv2 = conv_block(mid_channels, mid_channels)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels*2, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.upsample = nn.Upsample(scale_factor=patch_size, mode='bilinear', align_corners=False)

        self.refine = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels//2, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels//2, mid_channels//4, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels//4, out_ch, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, tokens, skips=None):
        # tokens: (B, N, D)
        # skips: list of tensors [(B,N,D), ...] may be empty or length<=3
        B, N, D = tokens.shape
        assert N == self.num_patches, f"expected {self.num_patches} patches but got {N}"

        x_main = self.project(tokens)  # (B, N, mid)
        x_main = x_main.permute(0,2,1).contiguous().view(B, self.mid, self.h, self.w)

        skip_feats = []
        if skips is not None and len(skips) > 0:
            # use up to first 3 skips
            for i in range(min(len(skips), 3)):
                s = skips[i]  # (B, N, D_s)
                s_proj = self.skip_proj[i](s)  # (B, N, skip_proj_dim)
                s_feat = s_proj.permute(0,2,1).contiguous().view(B, -1, self.h, self.w)
                skip_feats.append(s_feat)
        # if fewer than 3, pad with zeros
        while len(skip_feats) < 3:
            skip_feats.append(torch.zeros(B, self.skip_proj[0].out_features, self.h, self.w, device=tokens.device))

        x = torch.cat([x_main] + skip_feats, dim=1)  # concat on channel dim
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bottleneck(x)
        x = self.upsample(x)
        out = self.refine(x)
        return out

# ---------------------- Mask utilities ----------------------
class DehazeDecoder(nn.Module):
    """U-Net ·ç¸ñµÄÉÏ²ÉÑù½âÂëÆ÷£¨´Ó patch tokens »Ö¸´µ½Í¼Ïñ£©

    Éè¼ÆÒªµã£º
    - ½« token ÐòÁÐÖØËÜÎª (B, D, h, w) µÄÌØÕ÷Í¼£¨h = H/patch_size£©
    - ÔÚÌØÕ÷Í¼¼¶±ðÊ¹ÓÃ¼¸¸ö¾í»ý¿éÌáÈ¡/ÈÚºÏÐÅÏ¢
    - Ê¹ÓÃÖðÏñËØÉÏ²ÉÑù£¨Upsample£©½«ÌØÕ÷Í¼·Å´óµ½Ô­Ê¼·Ö±æÂÊ
    - ×îºóÓÃÉÙÁ¿¾í»ý½øÐÐÏ¸½ÚÐÞ¸´£¬Êä³ö·¶Î§ [0,1]

    ¸ÃÄ£¿é²¢²»ÊÇ¾­µä´øÌøÔ¾Á¬½ÓµÄ U-Net£¨ÒòÎª encoder ÊÇ ViT£©£¬µ«ÔÚ decoder ¶ËÊ¹ÓÃÁË U-Net ·ç¸ñµÄ¶à³ß¶È¾í»ýÓëÉÏ²ÉÑùÀ´¸ÄÉÆÎÆÀíºÍ±ßÔµÏ¸½Ú¡£
    """
    def __init__(self, img_size=224, patch_size=16, embed_dim=768, out_ch=3, mid_channels=256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2
        self.h = img_size // patch_size
        self.w = self.h

        # project token dim -> feature channels for conv processing
        self.project = nn.Linear(embed_dim, mid_channels)

        # encoder-like conv blocks (operating on token-grid)
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.conv1 = conv_block(mid_channels, mid_channels)
        self.conv2 = conv_block(mid_channels, mid_channels)

        # optional bottleneck to increase receptive field
        self.bottleneck = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels*2, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

        # upsample to image resolution using interpolation then refine
        self.upsample = nn.Upsample(scale_factor=patch_size, mode='bilinear', align_corners=False)

        self.refine = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels//2, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels//2, mid_channels//4, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels//4, out_ch, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, tokens):
        # tokens: (B, N, D)
        B, N, D = tokens.shape
        assert N == self.num_patches, f"expected {self.num_patches} patches but got {N}"

        # map tokens -> (B, mid_channels, h, w)
        x = self.project(tokens)  # (B, N, mid_channels)
        x = x.permute(0, 2, 1).contiguous()  # (B, mid_channels, N)
        x = x.view(B, -1, self.h, self.w)    # (B, mid_channels, h, w)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bottleneck(x)

        # upsample to original image size (H, W)
        x = self.upsample(x)  # (B, mid_channels, H, W)

        out = self.refine(x)  # (B, 3, H, W), sigmoid to [0,1]
        return out

# ---------------------- Mask utilities ----------------------
def random_patch_masking(batch_size, num_patches, mask_ratio, device, smoke_mask_patches: Optional[torch.Tensor]=None):
    # returns visible boolean mask (B, N) where True indicates visible (not masked)
    keep = int(num_patches * (1 - mask_ratio))
    vis_masks = torch.zeros((batch_size, num_patches), dtype=torch.bool, device=device)
    for b in range(batch_size):
        if smoke_mask_patches is not None:
            # prefer to mask patches inside smoke region: sample a mixed strategy
            smoke_idx = (smoke_mask_patches[b] > 0.5).nonzero(as_tuple=False).squeeze(1).cpu().numpy().tolist()
            non_idx = (smoke_mask_patches[b] <= 0.5).nonzero(as_tuple=False).squeeze(1).cpu().numpy().tolist()
            n_smoke = int(keep * 0.6)  # keep more visible outside smoke? we want encoder to see non-smoke? adjust
            n_smoke = max(0, min(len(smoke_idx), n_smoke))
            n_rest = keep - n_smoke
            chosen = []
            if n_smoke > 0 and len(smoke_idx) > 0:
                chosen.extend(random.sample(smoke_idx, n_smoke))
            if n_rest > 0 and len(non_idx) > 0:
                chosen.extend(random.sample(non_idx, n_rest))
            # if not enough, pad
            if len(chosen) < keep:
                all_idx = smoke_idx + non_idx
                rem = keep - len(chosen)
                chosen.extend(random.sample(all_idx, rem))
            vis_masks[b, chosen] = True
        else:
            perm = torch.randperm(num_patches, device=device)
            vis_masks[b, perm[:keep]] = True
    return vis_masks


def masks_to_patches(mask_tensor, patch_size):
    # mask_tensor: (B,1,H,W)
    B = mask_tensor.shape[0]
    C = mask_tensor.shape[1]
    p = patch_size
    H = mask_tensor.shape[2]
    W = mask_tensor.shape[3]
    assert H % p == 0 and W % p == 0
    x = mask_tensor.reshape(B, C, H//p, p, W//p, p)
    x = x.mean(dim=(3,5))  # average inside patch -> (B,1,h,w)
    x = x.flatten(2).transpose(1,2).squeeze(2)  # (B, N)
    return x


# ---------------------- Training script ----------------------

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = FireDehazeDataset(args.images_dir, args.masks_dir, args.flame_masks_dir, img_size=args.img_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    patch_size = args.patch_size
    num_patches = (args.img_size // patch_size) ** 2

    encoder = MAEEncoder(img_size=args.img_size, patch_size=patch_size, embed_dim=args.embed_dim, vit_model_name=args.vit_name)
    decoder = DehazeDecoder(img_size=args.img_size, patch_size=patch_size, embed_dim=args.embed_dim, out_ch=3)

    encoder = encoder.to(device)
    decoder = decoder.to(device)

    optim = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        decoder.train()
        total_loss = 0.0
        for batch in dataloader:
            imgs = batch['image'].to(device)  # B,3,H,W
            smoke = batch['smoke_mask'].to(device)  # B,1,H,W
            flame = batch['flame_mask'].to(device)

            B = imgs.shape[0]
            # patchify
            patches = patchify(imgs, patch_size)  # (B, N, p*p*C)

            # decide visible tokens (MAE masking). Optionally use smoke-aware masking
            smoke_patches = masks_to_patches(smoke, patch_size).to(device)  # (B,N)
            if args.smoke_aware_mask:
                visible = random_patch_masking(B, num_patches, args.mask_ratio, device, smoke_patches)
            else:
                visible = random_patch_masking(B, num_patches, args.mask_ratio, device, None)

            # feed only visible tokens to encoder
            token_inputs = []
            for b in range(B):
                idx = visible[b].nonzero(as_tuple=False).squeeze(1)
                token_inputs.append(patches[b, idx, :])
            # For simplicity require same visible count across batch; else pad to max
            max_vis = max([t.shape[0] for t in token_inputs])
            for b in range(B):
                n = token_inputs[b].shape[0]
                if n < max_vis:
                    pad = torch.zeros(max_vis - n, token_inputs[b].shape[1], device=device)
                    token_inputs[b] = torch.cat([token_inputs[b], pad], dim=0)
            token_inputs = torch.stack(token_inputs, dim=0)  # (B, M, Dpatch)

            # project patch pixels to embed dim if encoder expects embedding dim
            # For timm ViT we bypass: MAEEncoder expects images not raw patches for timm path.
            if _HAS_TIMM:
                # If using timm ViT, pass full image but encoder will only use visible indices to select tokens.
                enc_out, full_patches = encoder(imgs, visible_mask=visible)
                # enc_out: encoded visible tokens shape (B, M, D)
                # We need tokens for ALL patches to run decoder: create tokens_by_patches where masked tokens are zeros + learned mask token
                # Create a token tensor of shape (B, N, D)
                D = enc_out.shape[-1]
                tokens_all = torch.zeros(B, num_patches, D, device=device)
                mask_token = nn.Parameter(torch.zeros(D, device=device)) if not hasattr(train, 'mask_token') else train.mask_token
                # For simplicity, place encoded visible tokens back into their patch positions using visible indices order
                for b in range(B):
                    vis_idx = visible[b].nonzero(as_tuple=False).squeeze(1)
                    m = enc_out.shape[1] if enc_out.ndim == 3 else enc_out.shape[0]
                    tokens_all[b, vis_idx, :] = enc_out[b, :vis_idx.shape[0], :]
                    # masked tokens remain zeros; optionally set to mask token
                tokens_for_decoder = tokens_all
            else:
                # fallback encoder returns enc_out (B,N,D) and full patch embeddings
                enc_out, full_patches = encoder(imgs, visible_mask=None)
                # enc_out is for all tokens
                tokens_for_decoder = enc_out

            # decode
            recon = decoder(tokens_for_decoder)

            # compute losses: focus on smoke region reconstruction; strong identity on flame region
            l1 = F.l1_loss(recon * smoke, imgs * smoke, reduction='sum')
            denom_smoke = smoke.sum() * imgs.shape[1] + 1e-6
            smoke_loss = l1 / denom_smoke

            flame_l1 = F.l1_loss(recon * flame, imgs * flame, reduction='sum')
            denom_flame = flame.sum() * imgs.shape[1] + 1e-6
            flame_loss = flame_l1 / denom_flame

            loss = smoke_loss + args.flame_loss_weight * flame_loss

            optim.zero_grad()
            loss.backward()
            optim.step()

            total_loss += loss.item() * B

        avg_loss = total_loss / len(dataset)
        print(f"Epoch {epoch}/{args.epochs} - loss {avg_loss:.6f}")

        # save comparison images
        if epoch % args.save_every == 0 or epoch == 1:
            save_comparisons(encoder, decoder, dataset, device, args, epoch)
            torch.save({'encoder': encoder.state_dict(), 'decoder': decoder.state_dict()}, os.path.join(args.output_dir, f'model_epoch_{epoch}.pth'))


# ---------------------- Save comparisons ----------------------
def save_comparisons(encoder, decoder, dataset, device, args, epoch):
    encoder.eval()
    decoder.eval()
    n_show = min(8, len(dataset))
    indices = random.sample(range(len(dataset)), n_show)
    imgs = []
    recon_imgs = []
    fnames = []
    for i in indices:
        sample = dataset[i]
        img = sample['image'].unsqueeze(0).to(device)
        smoke = sample['smoke_mask'].unsqueeze(0).to(device)
        flame = sample['flame_mask'].unsqueeze(0).to(device)
        with torch.no_grad():
            # simple forward: no masking, let encoder return full tokens
            if _HAS_TIMM:
                enc_out, _ = encoder(img, visible_mask=None)
                tokens = enc_out
                # if enc_out is only per token, ensure tokens shape (B,N,D)
            else:
                enc_out, _ = encoder(img, visible_mask=None)
                tokens = enc_out
            recon = decoder(tokens)
        recon = recon.clamp(0,1).cpu().squeeze(0)
        imgs.append((img.cpu().squeeze(0)))
        recon_imgs.append(recon)
        fnames.append(sample['fname'])
    # make grid and save
    grid_rows = []
    for a,b,nm in zip(imgs, recon_imgs, fnames):
        pair = torch.cat([a, b], dim=2)  # side by side
        grid_rows.append(pair)
    grid = torch.cat(grid_rows, dim=1)
    utils.save_image(grid, os.path.join(args.output_dir, f'comparison_epoch_{epoch}.png'))
    print(f"Saved comparison to {os.path.join(args.output_dir, f'comparison_epoch_{epoch}.png')}")


# ---------------------- Argparse ----------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--images_dir', type=str, required=True)
    p.add_argument('--masks_dir', type=str, default=None, help='smoke masks dir')
    p.add_argument('--flame_masks_dir', type=str, default=None)
    p.add_argument('--output_dir', type=str, default='./output')
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--patch_size', type=int, default=16)
    p.add_argument('--embed_dim', type=int, default=768)
    p.add_argument('--vit_name', type=str, default='vit_base_patch16_224')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--mask_ratio', type=float, default=0.75)
    p.add_argument('--smoke_aware_mask', action='store_true', help='Prefer masking within smoke patches')
    p.add_argument('--flame_loss_weight', type=float, default=10.0)
    p.add_argument('--save_every', type=int, default=10)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
