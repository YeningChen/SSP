import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from datasets.sots_dataset import SOTSIndoorDataset
from models import SSPDehazeNet

# ========================
# ¡¾ÐÂÔö¡¿LPIPS
# ========================
import lpips
lpips_model = lpips.LPIPS(net='alex')  # alex/vgg/squeeze ¿ÉÑ¡
lpips_model = lpips_model.cuda()

# ========================
# ¡¾ÐÂÔö¡¿Edge Preservation Index
# ========================
import torch.nn as nn

sobel_x = torch.tensor([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=torch.float32).view(1,1,3,3)
sobel_y = torch.tensor([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]], dtype=torch.float32).view(1,1,3,3)

sobel_x = sobel_x.cuda()
sobel_y = sobel_y.cuda()

def calc_edge_map(img):
    # img: [B,3,H,W] ¡ú gray ¡ú edge
    gray = 0.299*img[:,0:1] + 0.587*img[:,1:2] + 0.114*img[:,2:3]
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    edge = torch.sqrt(gx**2 + gy**2 + 1e-6)
    return edge

def calc_epi(pred, gt):
    e1 = calc_edge_map(pred)
    e2 = calc_edge_map(gt)

    e1 = e1.view(-1)
    e2 = e2.view(-1)

    e1 = e1 - e1.mean()
    e2 = e2 - e2.mean()

    corr = torch.sum(e1 * e2) / (torch.sqrt(torch.sum(e1**2)) * torch.sqrt(torch.sum(e2**2)) + 1e-8)
    return corr.item()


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
# Sliding-window inference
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

    ys = list(range(0, Hp - window_size + 1, stride))
    xs = list(range(0, Wp - window_size + 1, stride))
    if ys[-1] != Hp - window_size:
        ys.append(Hp - window_size)
    if xs[-1] != Wp - window_size:
        xs.append(Wp - window_size)

    for y in ys:
        for x in xs:
            patch = img_pad[:, :, y:y + window_size, x:x + window_size]
            out_patch = model(patch)
            out_patch = torch.clamp(out_patch, 0.0, 1.0)

            output[:, :, y:y + window_size, x:x + window_size] += out_patch
            weight[:, :, y:y + window_size, x:x + window_size] += 1.0

    output = output / weight
    output = output[:, :, :H, :W]
    return output


# ------------------------
# Main
# ------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Dataset
    hazy_dir = "./data/SOTS/indoor/hazy"
    gt_dir = "./data/SOTS/indoor/gt"
    dataset = SOTSIndoorDataset(hazy_dir, gt_dir, crop_border=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Model
    model = SSPDehazeNet(
        img_size=256,
        mae_patch=8,
        mae_embed=384,
        mae_depth=8,
        mae_heads=6,
        encoder_type="transformer",
        dehaze_cfg=None
    )

    ckpt = torch.load("./checkpoints/ITS_v2/model_best.pth", map_location=device)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()

    # ========================
    # Statistics
    # ========================
    psnr_sum = 0.0
    ssim_sum = 0.0
    lpips_sum = 0.0
    epi_sum = 0.0
    time_sum = 0.0
    cnt = 0

    # ========================
    # ¡¾ÐÞ¸Ä¡¿Êä³öÄ¿Â¼
    # ========================
    save_dir = "/media/lab514/3f37687c-506b-4132-8202-eb93c9034236/cyn/MAE/data/SOTS/result/SSP"
    os.makedirs(save_dir, exist_ok=True)

    print("\n[Testing on SOTS-Indoor]")
    print("-" * 80)

    for i, (hazy, gt) in enumerate(loader):
        hazy, gt = hazy.to(device), gt.to(device)

        torch.cuda.synchronize()
        start_time = time.time()

        pred = sliding_inference(
            model, hazy, device,
            window_size=256,
            overlap=32
        )

        torch.cuda.synchronize()
        elapsed = time.time() - start_time

        pred = torch.clamp(pred, 0.0, 1.0)

        # ========================
        # Metrics
        # ========================
        psnr = calc_psnr(pred, gt)
        ssim = calc_ssim(pred, gt)

        lp = lpips_model(pred*2-1, gt*2-1).mean().item()   # LPIPSÊäÈë·¶Î§[-1,1]
        epi = calc_epi(pred, gt)

        psnr_sum += psnr
        ssim_sum += ssim
        lpips_sum += lp
        epi_sum += epi
        time_sum += elapsed
        cnt += 1

        print(
            f"[{cnt:03d}] "
            f"PSNR={psnr:.3f} | "
            f"SSIM={ssim:.4f} | "
            f"LPIPS={lp:.4f} | "
            f"EPI={epi:.4f} | "
            f"Time={elapsed:.4f}s"
        )

        # ========================
        # ¡¾ÐÞ¸Ä¡¿Ö»±£´æÊä³öÍ¼
        # ========================
        save_path = os.path.join(save_dir, f"{cnt:04d}.png")
        save_image(pred, save_path)

    print("-" * 80)
    print(
        f"[Summary]\n"
        f"Average PSNR : {psnr_sum / cnt:.3f}\n"
        f"Average SSIM : {ssim_sum / cnt:.4f}\n"
        f"Average LPIPS: {lpips_sum / cnt:.4f}\n"
        f"Average EPI  : {epi_sum / cnt:.4f}\n"
        f"Total Time   : {time_sum:.2f}s\n"
        f"Avg Time/img : {time_sum / cnt:.4f}s"
    )


if __name__ == "__main__":
    main()
