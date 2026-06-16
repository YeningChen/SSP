import os
import argparse
import random
from glob import glob
from tqdm import tqdm
from utils.inference import sliding_window_inference
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from torch.cuda.amp import GradScaler, autocast
import re

from models import SSPDehazeNet
from datasets.res_dataset import PairedPatchDataset
from losses import CombinedLoss
from datasets.its_dataset import ITSDataset
from datasets.sots_dataset import SOTSIndoorDataset
from datasets.ots_dataset import OTSDataset
from datasets.sots_out_dataset import SOTSOutdoorDataset

# reproducible-ish
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

# ------------------------
# metrics
# ------------------------
def calc_psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return 100.0
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse)).item()

def calc_ssim(pred, target):
    # simple differentiable-ish ssim: same as before (per-batch mean)
    C1 = 0.01**2
    C2 = 0.03**2
    mu_x = pred.mean(dim=[2, 3], keepdim=True)
    mu_y = target.mean(dim=[2, 3], keepdim=True)
    sigma_x = ((pred - mu_x) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_y = ((target - mu_y) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean(dim=[2, 3], keepdim=True)
    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
           ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))
    return ssim.mean().item()

# ------------------------
# evaluation using sliding-window (no interpolation)
# ------------------------
@torch.no_grad()
def evaluate_sliding(model, dataset, device, patch_size=256, overlap=32, max_images=30):
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    psnr_sum, ssim_sum, cnt = 0.0, 0.0, 0

    for batch in loader:
        if len(batch) == 3:
            hazy, clear, _ = batch
        else:
            hazy, clear = batch

        hazy = hazy.to(device)
        clear = clear.to(device)

        # sliding-window inference (returns torch tensor same size as input)
        with torch.cuda.amp.autocast(True):
            pred = sliding_inference(
                model,
                hazy,
                device,
                window_size=patch_size,
                overlap=overlap
            )
        if torch.isnan(pred).any() or torch.isinf(pred).any():
            print(f"[Warning] NaN or Inf detected in prediction for: {name[0]}. Cleaning for metric calc.")
            pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)

        pred = torch.clamp(pred, 0., 1.)
        # ensure same size
        target = clear

        psnr_sum += calc_psnr(pred, target)
        ssim_sum += calc_ssim(pred, target)
        cnt += 1
        if cnt >= max_images:
            break

    if cnt == 0:
        return -1.0, -1.0
    return psnr_sum / cnt, ssim_sum / cnt

# ------------------------
# evaluation for SOTS (full-resolution, padding)
# ------------------------
@torch.no_grad()
def evaluate_sots_padding(model, dataset, device, patch_size=256, max_images=30):
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    psnr_sum, ssim_sum, cnt = 0.0, 0.0, 0

    for batch in loader:
        name = ["unknown"]
        if len(batch) == 3:
            hazy, clear, name = batch
        else:
            hazy, clear = batch

        pred = sliding_window_inference(
            model,
            hazy,
            patch_size=patch_size,
            overlap=32  # ÍÆ¼ö 32 »ò 64
        )
        if torch.isnan(pred).any():
            print(f"[!!!!] ALERT: Image {name[0]} produced NaN values!")
        pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
        pred = pred.clamp(0.0, 1.0)

        psnr_sum += calc_psnr(pred, clear)
        ssim_sum += calc_ssim(pred, clear)
        cnt += 1

        # ¿ÉÑ¡£º±£´æ¿ÉÊÓ»¯
        save_dir = "results/sots_vis"
        os.makedirs(save_dir, exist_ok=True)
        filename = name[0]
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            filename = filename + ".png"

        save_image(
            torch.cat([hazy, pred, clear], dim=0),
            os.path.join(save_dir, filename),
            nrow=3
        )

        if cnt >= max_images:
            break

    return psnr_sum / cnt, ssim_sum / cnt

def make_weight(window_size, device):
    y = torch.linspace(-1, 1, window_size, device=device)
    x = torch.linspace(-1, 1, window_size, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    w = torch.exp(-(xx**2 + yy**2) / 0.5)
    return w.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
# ------------------------
# sliding-window inference util
# ------------------------
@torch.no_grad()
def sliding_inference(model, img, device, window_size=256, overlap=32):
    """
    img: (1, C, H, W) torch tensor on device
    returns: (1, C, H, W)
    """
    _, C, H, W = img.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size

    img_pad = F.pad(img, (0, pad_w, 0, pad_h), mode='reflect')  # (1, C, H+pad_h, W+pad_w)
    Hp, Wp = img_pad.shape[2], img_pad.shape[3]

    stride = window_size - overlap
    # accumulation buffers
    output = torch.zeros(1, C, Hp, Wp, device=device)
    weight = torch.zeros(1, 1, Hp, Wp, device=device)
    weight_patch = make_weight(window_size, device)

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
            output[:, :, y:y + window_size, x:x + window_size] += out_patch * weight_patch
            weight[:, :, y:y + window_size, x:x + window_size] += weight_patch

    # normalize
    output = output / weight
    output = output[:, :, :H, :W]
    return output

# ------------------------
# full-image padding inference (for SOTS)
# ------------------------
@torch.no_grad()
def padding_inference(model, img, patch_size=256):
    """
    img: (1, C, H, W)
    return: (1, C, H, W)
    """
    _, _, H, W = img.shape

    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size

    img_pad = F.pad(img, (0, pad_w, 0, pad_h), mode="reflect")

    out_pad = model(img_pad)
    out = out_pad[:, :, :H, :W]

    return out


# ------------------------
# main train loop
# ------------------------
def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # dataset: paired hazy/clear without resizing; random crop inside dataset
    train_set = PairedPatchDataset(
        hazy_dir=os.path.join(args.data_root, "train/hazy"),
        clear_dir=os.path.join(args.data_root, "train/clear"),
        patch_size=args.patch_size,
        augment=True
    )

    '''train_set = ITSDataset(
        hazy_dir=os.path.join(args.data_root, "ITS_v2/hazy"),
        clear_dir=os.path.join(args.data_root, "ITS_v2/clear"),
        patch_size=args.patch_size,
        augment=True
    )'''
    '''train_set = OTSDataset(
        root_dir=os.path.join(args.data_root, "OTS"),
        patch_size=args.patch_size,
        augment=True,
        parts=["part1", "part2", "part3", "part4"]
    )'''

    if len(train_set) == 0:
        raise RuntimeError("No training images found under " + args.data_root)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,  # Èç¹ûÄãÃüÁîÐÐÃ»´«£¬Ä¬ÈÏÊÇ 4
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False
    )
    # -------------------
    # validation set
    # -------------------
    eval_set = None
    #RESIDE-6k 验证采用如下代码
    if args.val_hazy and args.val_clear:
        eval_set = PairedPatchDataset(
            hazy_dir=args.val_hazy,
            clear_dir=args.val_clear,
            patch_size=None,
            augment=False
        )
    #SOTS_indoor 采用如下验证
    '''if args.val_hazy and args.val_clear:
        eval_set = SOTSIndoorDataset(
            hazy_dir=args.val_hazy,
            gt_dir=args.val_clear,
            crop_border=True
        )'''

    '''if args.val_hazy:
        eval_set = SOTSOutdoorDataset(
            root_dir=args.val_hazy
        )'''

    # build model with mae_patch = user supplied (8)
    model = SSPDehazeNet(img_size= args.patch_size, mae_patch=args.mae_patch, mae_embed=args.mae_embed, mae_depth=args.mae_depth, mae_heads=args.mae_heads, dehaze_cfg=None)
    model = model.to(device)

    # loss
    criterion = CombinedLoss(
        w_l1=args.w_l1, w_ssim=args.w_ssim, w_per=args.w_per, w_lpips=args.w_lpips
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)  # ½¨ÒéÓÃAdamW
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler()

    # resume
    start_epoch = 1
    best_psnr = -1.0
    if args.resume and os.path.isfile(args.resume):
        print("Resuming from", args.resume)
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and ("model" in ckpt or "state_dict" in ckpt):
            st = ckpt.get("model", ckpt.get("state_dict", None))
            if st is not None:
                model.load_state_dict(st)
            else:
                model.load_state_dict(ckpt)
            if "optimizer" in ckpt and ckpt["optimizer"] is not None:
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                    print("[Info] Loaded optimizer state")
                except Exception as e:
                    print("[Warn] Failed to load optimizer state:", e)
            if "epoch" in ckpt:
                start_epoch = int(ckpt["epoch"]) + 1
            if "best_psnr" in ckpt:
                best_psnr = float(ckpt["best_psnr"])
        else:
            model.load_state_dict(ckpt)
        print(f"Continue from epoch {start_epoch}, best_psnr={best_psnr:.3f}")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        iters = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for hazy, clear in pbar:
            hazy = hazy.to(device, non_blocking=True)
            clear = clear.to(device, non_blocking=True)

            with autocast():
                out = model(hazy)
                out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
                out = out.clamp(0.0, 1.0)

            out_fp32 = out.float()
            clear_fp32 = clear.float()

            loss_out = criterion(out_fp32, clear_fp32)
            if isinstance(loss_out, (tuple, list)):
                loss = loss_out[0]
                loss_info = loss_out[1] if len(loss_out) > 1 else {}
            else:
                loss = loss_out
                loss_info = {}

            if not torch.isfinite(loss):
                print("[Warning] non-finite loss, skipping batch")

                optimizer.zero_grad(set_to_none=True)
                scaler.update()  # ÖØÖÃ scaler ×´Ì¬
                torch.cuda.empty_cache()  # ¡ï¹Ø¼ü
                continue

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            iters += 1
            pbar.set_postfix({"loss": float(loss.item())})

        avg_loss = loss_sum / max(1, iters)
        print(f"Epoch {epoch} | Avg loss: {avg_loss:.4f}")

        # save sample image (random example)
        with torch.no_grad():
            ridx = random.randint(0, len(train_set) - 1)
            sample = train_set[ridx]
            hazy_s, clear_s = sample[:2]
            hazy_s = hazy_s.unsqueeze(0).to(device)
            clear_s = clear_s.unsqueeze(0).to(device)
            pred_s = model(hazy_s)
            comp = torch.cat([clear_s.clamp(0,1), hazy_s.clamp(0,1), pred_s.clamp(0,1)], dim=0)
            save_image(comp, f"./results/epoch_{epoch}_sample.png", nrow=3, normalize=False)

            # -------------------
            # Evaluation & Save
            # -------------------
            if eval_set is not None and (
                    epoch % args.eval_every == 0 or epoch == args.epochs
            ):
                if isinstance(eval_set, SOTSOutdoorDataset):
                    psnr, ssim = evaluate_sots_padding(
                        model,
                        eval_set,
                        device,
                        patch_size=args.patch_size,
                        max_images=args.eval_max_images
                    )
                else:
                    psnr, ssim = evaluate_sliding(
                        model,
                        eval_set,
                        device,
                        patch_size=args.patch_size,
                        overlap=args.eval_overlap,
                        max_images=args.eval_max_images
                    )
                print(f"[Eval] Epoch {epoch} | PSNR={psnr:.3f}, SSIM={ssim:.4f}")

                ckpt = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_psnr": best_psnr
                }
                torch.save(ckpt, f"checkpoints/model_epoch_{epoch}.pth")

                if psnr > best_psnr:
                    best_psnr = psnr
                    ckpt["best_psnr"] = best_psnr
                    torch.save(ckpt, "checkpoints/model_best.pth")
                    print(f"[Info] New best model saved: PSNR={best_psnr:.3f}")
        avg_loss = loss_sum / max(1, iters)
        scheduler.step()  # ¸üÐÂÑ§Ï°ÂÊ
        print(f"Epoch {epoch} | Avg loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
    # final save
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": args.epochs,
        "best_psnr": best_psnr
    }, "checkpoints/model_final.pth")
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="./data/RESIDE", help="root with subfolders hazy/ clear/")
    parser.add_argument("--patch_size", type=int, default=256, help="training patch size (no resize)")
    parser.add_argument("--mae_patch", type=int, default=8, help="MAE patch size (set to 8 per your comment)")
    parser.add_argument("--mae_embed", type=int, default=384)
    parser.add_argument("--mae_depth", type=int, default=4)#Encoder层数
    parser.add_argument("--mae_heads", type=int, default=6)

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--w_l1", type=float, default=1.0)
    parser.add_argument("--w_ssim", type=float, default=0.3)
    parser.add_argument("--w_per", type=float, default=0.0)
    parser.add_argument("--w_lpips", type=float, default=0.0)

    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--eval_patch_size", type=int, default=256)
    parser.add_argument("--eval_overlap", type=int, default=64)
    parser.add_argument("--eval_max_images", type=int, default=30)

    parser.add_argument("--val_hazy", type=str, default="", help="validation hazy folder")
    parser.add_argument("--val_clear", type=str, default="", help="validation clear folder")

    args = parser.parse_args()
    train(args)