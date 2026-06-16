# eval.py
import torch
from torch.utils.data import DataLoader
from datasets import PairedDehazeDataset
from models import get_model
from config import cfg
from utils import psnr, tensor_to_image
from losses import ssim
import os
import math
def evaluate(checkpoint):
    device = cfg.device
    model = get_model(img_size=cfg.img_size).to(device)
    ck = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()

    ds = PairedDehazeDataset(cfg.val_hazy, cfg.val_clear, img_size=cfg.img_size, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    total_psnr = 0.0
    total_ssim = 0.0
    with torch.no_grad():
        for i, (hazy, clear, name) in enumerate(loader):
            hazy = hazy.to(device)
            clear = clear.to(device)
            pred = model(hazy)
            pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
            pred = pred.clamp(0.0, 1.0)
            # unnormalize
            mean = torch.tensor([0.485,0.456,0.406], device=pred.device).view(1,3,1,1)
            std = torch.tensor([0.229,0.224,0.225], device=pred.device).view(1,3,1,1)
            pred_u = pred * std + mean
            clear_u = clear * std + mean
            pred_u = torch.nan_to_num(pred_u, nan=0.0, posinf=1.0, neginf=0.0)
            pred_u = pred_u.clamp(0.0, 1.0)
            clear_u = clear_u.clamp(0.0, 1.0)
            cur_psnr = psnr(pred_u, clear_u)
            cur_ssim = ssim(pred_u, clear_u).item()

            # ===== ÐÂÔö£ºÌø¹ý NaN =====
            if not math.isfinite(cur_psnr) or not math.isfinite(cur_ssim):
                print(f"[Warn] Skip image {name[0]} due to NaN")
                continue
            # ==========================

            total_psnr += cur_psnr
            total_ssim += cur_ssim
            if i < 20:
                out_img = tensor_to_image(pred[0], unnormalize=True)
                out_img.save(os.path.join(cfg.save_dir, f"eval_{i}_{name[0]}"))
    n = max(1, len(loader))
    print(f"Eval PSNR: {total_psnr/n:.3f}, SSIM: {total_ssim/n:.4f}")

if __name__ == "__main__":
    ckpt = os.path.join(cfg.save_dir, "ckpt_epoch_100.pth")
    evaluate(ckpt)