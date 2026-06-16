import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from datasets.sots_dataset import SOTSIndoorDataset
from models import MAE_DehazeFormer


# ------------------------
# Metrics
# ------------------------
def calc_psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return 100.0
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse)).item()


def calc_ssim(pred, target):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu_x = pred.mean(dim=[2, 3], keepdim=True)
    mu_y = target.mean(dim=[2, 3], keepdim=True)
    sigma_x = ((pred - mu_x) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_y = ((target - mu_y) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean(dim=[2, 3], keepdim=True)

    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
    )
    return ssim.mean().item()


# ------------------------
# Sliding inference
# ------------------------
@torch.no_grad()
def sliding_inference(model, img, device, window_size=256, overlap=32):
    _, C, H, W = img.shape

    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    img_pad = F.pad(img, (0, pad_w, 0, pad_h), mode='reflect').to(device)

    Hp, Wp = img_pad.shape[2:]
    stride = window_size - overlap

    output = torch.zeros(1, C, Hp, Wp, device=device)
    weight = torch.zeros(1, 1, Hp, Wp, device=device)

    for y in range(0, Hp - window_size + 1, stride):
        for x in range(0, Wp - window_size + 1, stride):
            patch = img_pad[:, :, y:y + window_size, x:x + window_size]
            out_patch = torch.clamp(model(patch), 0.0, 1.0)
            output[:, :, y:y + window_size, x:x + window_size] += out_patch
            weight[:, :, y:y + window_size, x:x + window_size] += 1.0

    output = output / weight
    return output[:, :, :H, :W]


# ------------------------
# Main
# ------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    dataset = SOTSIndoorDataset(
        "./data/SOTS/indoor/hazy",
        "./data/SOTS/indoor/GT",
        crop_border=True
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = MAE_DehazeFormer(
        img_size=256,
        mae_patch=8,
        mae_embed=384,
        mae_depth=8,
        mae_heads=6,
        encoder_type="none",   # ¡ï ÏûÈÚ
        dehaze_cfg=None
    )

    ckpt = torch.load("./checkpoints/none/model_best.pth", map_location=device)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    print("Encoder type:", model.mae.encoder_type)
    print("MAE blocks:", model.mae.blocks)

    psnr_sum, ssim_sum, time_sum, cnt = 0.0, 0.0, 0.0, 0
    os.makedirs("./results_none", exist_ok=True)

    for hazy, gt in loader:
        hazy, gt = hazy.to(device), gt.to(device)

        torch.cuda.synchronize()
        start = time.time()
        pred = sliding_inference(model, hazy, device)
        torch.cuda.synchronize()
        elapsed = time.time() - start

        psnr_sum += calc_psnr(pred, gt)
        ssim_sum += calc_ssim(pred, gt)
        time_sum += elapsed
        cnt += 1

        if cnt <= 5:
            save_image(
                torch.cat([hazy, pred, gt], dim=0),
                f"./results_none/{cnt:03d}.png",
                nrow=3
            )

        print(f"[{cnt:03d}] PSNR={psnr_sum/cnt:.3f} SSIM={ssim_sum/cnt:.4f}")

    print("\n=== NONE Encoder Ablation ===")
    print(f"PSNR: {psnr_sum / cnt:.3f}")
    print(f"SSIM: {ssim_sum / cnt:.4f}")
    print(f"Time : {time_sum / cnt:.4f}s")


if __name__ == "__main__":
    main()