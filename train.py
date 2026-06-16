import os
import argparse
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from models import SSPDehazeNet
from datasets.res_dataset import PairedPatchDataset
from datasets.its_dataset import ITSDataset
from datasets.ots_dataset import OTSDataset
from datasets.sots_dataset import SOTSIndoorDataset
from datasets.sots_out_dataset import SOTSOutdoorDataset
from utils.inference import sliding_window_inference
from losses import CombinedLoss

# 环境优化设置
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


# ------------------------
# 核心指标计算
# ------------------------
def calc_psnr(pred, target):
    mse = F.mse_loss(pred, target)
    return 100.0 if mse == 0 else 20.0 * torch.log10(1.0 / torch.sqrt(mse)).item()


def calc_ssim(pred, target):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_x, mu_y = pred.mean(dim=[2, 3], keepdim=True), target.mean(dim=[2, 3], keepdim=True)
    sigma_x = ((pred - mu_x) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_y = ((target - mu_y) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean(dim=[2, 3], keepdim=True)
    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
    return ssim.mean().item()


# ------------------------
# 数据集选择逻辑
# ------------------------
def get_dataloaders(args):
    if args.dataset == "ITS":
        train_set = ITSDataset(
            hazy_dir=os.path.join(args.data_root, "ITS_v2/hazy"),
            clear_dir=os.path.join(args.data_root, "ITS_v2/GT"),
            patch_size=args.patch_size, augment=True
        )
    elif args.dataset == "OTS":
        train_set = OTSDataset(
            root_dir=os.path.join(args.data_root, "OTS"),
            patch_size=args.patch_size, augment=True
        )
    else:
        train_set = PairedPatchDataset(
            hazy_dir=os.path.join(args.data_root, "train/hazy"),
            clear_dir=os.path.join(args.data_root, "train/clear"),
            patch_size=args.patch_size, augment=True
        )

    eval_set = None
    if args.val_hazy:
        if "SOTS/indoor" in args.val_hazy:
            eval_set = SOTSIndoorDataset(hazy_dir=args.val_hazy, gt_dir=args.val_clear, crop_border=True)
        elif "SOTS/outdoor" in args.val_hazy:
            eval_set = SOTSOutdoorDataset(root_dir=args.val_hazy)
        else:
            eval_set = PairedPatchDataset(hazy_dir=args.val_hazy, clear_dir=args.val_clear, patch_size=None,
                                          augment=False)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        drop_last=True, num_workers=args.num_workers, pin_memory=True
    )
    return train_loader, eval_set


# ------------------------
# 训练主循环
# ------------------------
def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, eval_set = get_dataloaders(args)

    model = SSPDehazeNet(
        img_size=args.patch_size, mae_patch=args.mae_patch,
        mae_embed=args.mae_embed, mae_depth=args.mae_depth, mae_heads=args.mae_heads,
        encoder_type="transformer"
    ).to(device)

    criterion = CombinedLoss(w_l1=args.w_l1, w_ssim=args.w_ssim, w_per=args.w_per, w_lpips=args.w_lpips).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler()

    start_epoch, best_psnr = 1, -1.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        # 使用 strict=False 处理可能存在的参数不匹配
        model.load_state_dict(ckpt.get("model", ckpt), strict=False)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_psnr = ckpt.get("best_psnr", -1.0)
        print(f"Resumed from epoch {start_epoch}, best_psnr: {best_psnr:.3f}")

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for hazy, clear in pbar:
            hazy, clear = hazy.to(device, non_blocking=True), clear.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast():
                out = model(hazy)
                loss_val = criterion(out.float(), clear.float())

                if isinstance(loss_val, (tuple, list)):
                    loss = loss_val[0]
                else:
                    loss = loss_val

            if not torch.isfinite(loss):
                print(f"[Warning] Loss is {loss.item()}, skipping batch")
                continue

            # 核心修正：只保留一个 backward 调用
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            # 使用 .item() 累加，避免计算图积压
            loss_sum += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # 验证逻辑
        if eval_set and epoch % args.eval_every == 0:
            model.eval()
            psnr_val, cnt = 0.0, 0
            with torch.no_grad():
                for batch in DataLoader(eval_set, batch_size=1):
                    hazy_v, clear_v = batch[0], batch[1]
                    pred_v = sliding_window_inference(model, hazy_v.to(device), patch_size=args.patch_size)
                    psnr_val += calc_psnr(pred_v.clamp(0, 1), clear_v.to(device))
                    cnt += 1
                    if cnt >= args.eval_max_images: break

            avg_psnr = psnr_val / max(1, cnt)
            print(f"\n[Eval] Epoch {epoch} | PSNR: {avg_psnr:.3f}")
            if avg_psnr > best_psnr:
                best_psnr = avg_psnr
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_psnr": best_psnr
                }, "checkpoints/model_best.pth")

        scheduler.step()
        torch.save({
            "model": model.state_dict(),
            "epoch": epoch,
            "best_psnr": best_psnr
        }, f"checkpoints/model_epoch_{epoch}.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="OTS", choices=["ITS", "OTS", "Paired"])
    parser.add_argument("--data_root", default="./data/RESIDE")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--mae_patch", type=int, default=8)
    parser.add_argument("--mae_embed", type=int, default=384)
    parser.add_argument("--mae_depth", type=int, default=8)
    parser.add_argument("--mae_heads", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--w_l1", type=float, default=1.0)
    parser.add_argument("--w_ssim", type=float, default=0.3)
    parser.add_argument("--w_per", type=float, default=0.0)
    parser.add_argument("--w_lpips", type=float, default=0.0)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--eval_max_images", type=int, default=30)
    parser.add_argument("--val_hazy", type=str, default="")
    parser.add_argument("--val_clear", type=str, default="")

    args = parser.parse_args()
    train(args)