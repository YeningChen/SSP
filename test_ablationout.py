import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models import MAE_DehazeFormer
from datasets.sots_dataset import SOTSIndoorDataset
from datasets.sots_out_dataset import SOTSOutdoorDataset

# ========================
# ¡¾ÐÂÔö¡¿LPIPS
# ========================
import lpips
lpips_model = lpips.LPIPS(net='alex').cuda()

# ========================
# ¡¾ÐÂÔö¡¿Edge Preservation Index
# ========================
sobel_x = torch.tensor([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=torch.float32).view(1,1,3,3).cuda()
sobel_y = torch.tensor([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]], dtype=torch.float32).view(1,1,3,3).cuda()

def calc_edge_map(img):
    gray = 0.299*img[:,0:1] + 0.587*img[:,1:2] + 0.114*img[:,2:3]
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    edge = torch.sqrt(gx**2 + gy**2 + 1e-6)
    return edge

def calc_epi(pred, gt):
    e1 = calc_edge_map(pred).view(-1)
    e2 = calc_edge_map(gt).view(-1)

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
    C1 = 0.01**2
    C2 = 0.03**2
    mu_x = pred.mean(dim=[2,3], keepdim=True)
    mu_y = target.mean(dim=[2,3], keepdim=True)
    sigma_x = ((pred - mu_x) **2).mean(dim=[2,3], keepdim=True)
    sigma_y = ((pred - mu_y) **2).mean(dim=[2,3], keepdim=True)
    sigma_xy = ((pred - mu_x)*(target - mu_y)).mean(dim=[2,3], keepdim=True)
    ssim = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sigma_x + sigma_y + C2))
    return ssim.mean().item()

# ------------------------
# Gaussian weighted sliding-window inference
# ------------------------
@torch.no_grad()
def sliding_inference_gaussian(model, img, device, window_size=256, overlap=64):
    _, C, H, W = img.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    img_pad = F.pad(img, (0,pad_w,0,pad_h), mode='reflect')
    Hp, Wp = img_pad.shape[2], img_pad.shape[3]
    stride = window_size - overlap

    output = torch.zeros(1, C, Hp, Wp, device=device)
    weight = torch.zeros(1, 1, Hp, Wp, device=device)

    # Gaussian weight map
    ax = torch.linspace(-1,1,window_size, device=device)
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    weight_map = torch.exp(-(xx**2 + yy**2)/0.5).unsqueeze(0).unsqueeze(0)

    ys = list(range(0, Hp - window_size + 1, stride))
    xs = list(range(0, Wp - window_size + 1, stride))
    if ys[-1] != Hp - window_size:
        ys.append(Hp - window_size)
    if xs[-1] != Wp - window_size:
        xs.append(Wp - window_size)

    for y in ys:
        for x in xs:
            patch = img_pad[:, :, y:y+window_size, x:x+window_size]
            out_patch = model(patch)
            out_patch = torch.nan_to_num(out_patch, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            output[:, :, y:y+window_size, x:x+window_size] += out_patch * weight_map
            weight[:, :, y:y+window_size, x:x+window_size] += weight_map

    output = output / weight
    output = output[:, :, :H, :W]
    return output

# ------------------------
# Test function
# ------------------------
def test_sots(model, dataset, device, window_size=256, overlap=64):

    # ========================
    # ¡¾ÐÞ¸Ä¡¿±£´æÂ·¾¶
    # ========================
    save_dir = "/media/lab514/3f37687c-506b-4132-8202-eb93c9034236/cyn/MAE/data/SOTS/result/SSP_6k"
    os.makedirs(save_dir, exist_ok=True)

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    psnr_sum, ssim_sum, lpips_sum, epi_sum, cnt = 0.0, 0.0, 0.0, 0.0, 0

    model.eval()
    for i, data in enumerate(loader):
        if len(data) == 2:
            hazy, gt = data
            img_id = f"{i:04d}"
        else:
            hazy, gt, img_id = data
            img_id = img_id[0]

        hazy, gt = hazy.to(device), gt.to(device)
        pred = sliding_inference_gaussian(model, hazy, device, window_size, overlap)

        psnr = calc_psnr(pred, gt)
        ssim = calc_ssim(pred, gt)
        lp = lpips_model(pred*2-1, gt*2-1).mean().item()
        epi = calc_epi(pred, gt)

        psnr_sum += psnr
        ssim_sum += ssim
        lpips_sum += lp
        epi_sum += epi
        cnt += 1

        print(f"[{cnt:03d}] PSNR={psnr:.3f} | SSIM={ssim:.4f} | LPIPS={lp:.4f} | EPI={epi:.4f}")

        # ========================
        # ¡¾ÐÞ¸Ä¡¿Ö»±£´æÊä³öÍ¼
        # ========================
        save_image(pred, os.path.join(save_dir, f"{img_id}.png"))

    avg_psnr = psnr_sum / cnt
    avg_ssim = ssim_sum / cnt
    avg_lpips = lpips_sum / cnt
    avg_epi = epi_sum / cnt

    print("-"*80)
    print(f"[SOTS-Outdoor Summary]")
    print(f"PSNR : {avg_psnr:.3f}")
    print(f"SSIM : {avg_ssim:.4f}")
    print(f"LPIPS: {avg_lpips:.4f}")
    print(f"EPI  : {avg_epi:.4f}")
    print("-"*80)

    return avg_psnr, avg_ssim, avg_lpips, avg_epi


# ------------------------
# Main
# ------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # 1. Load model
    model = MAE_DehazeFormer(
        img_size=256,
        mae_patch=8,
        mae_embed=384,
        encoder_type="transformer",
        mae_depth=4,
        mae_heads=6
    ).to(device)

    # Load trained weights
    checkpoint = torch.load("./checkpoints/model_best.pth", map_location=device)
    model.load_state_dict(checkpoint["model"])
    print("[Info] Loaded OTS-trained weights.")

    # 2. Select dataset
    dataset = SOTSOutdoorDataset(root_dir="./data/SOTS/outdoor")

    # 3. Run test
    test_sots(model, dataset, device, window_size=256, overlap=128)
