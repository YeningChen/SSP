import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models import MAE_DehazeFormer
from datasets.sots_out_dataset import SOTSOutdoorDataset  # ¸ù¾ÝÄúµÄÊý¾Ý¼¯ÐÞ¸Ä
from train import calc_psnr, calc_ssim, sliding_window_inference  # ¸´ÓÃÖ®Ç°µÄº¯Êý


def quick_val():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Checking on device: {device}")

    # 1. ÕâÀïµÄ²ÎÊý±ØÐëºÍÄúÑµÁ·Ê±ÍêÈ«Ò»ÖÂ
    model = MAE_DehazeFormer(
        img_size=256,
        mae_patch=8,
        mae_embed=768,
        mae_depth=12,
        mae_heads=12
    ).to(device)

    # 2. ¼ÓÔØÈ¨ÖØ
    ckpt_path = "./checkpoints/model_best.pth"
    if not os.path.exists(ckpt_path):
        print(f"Error: No checkpoint found at {ckpt_path}")
        return

    print(f"Loading weights from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    # 3. ¼ÓÔØÑéÖ¤¼¯ (È¡Ç° 3 ÕÅÍ¼)
    # ÇëÈ·±£Â·¾¶Ö¸Ïò SOTS ËùÔÚµÄÄ¿Â¼
    val_root = "./data/SOTS/outdoor"
    if not os.path.exists(val_root):
        print(f"Error: Data path {val_root} not found")
        return

    dataset = SOTSOutdoorDataset(root_dir=val_root)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    print("--- Starting Evaluation Check ---")

    with torch.no_grad():
        for i, (hazy, clear, name) in enumerate(loader):
            if i >= 3: break  # Ö»²âÇ°ÈýÕÅ

            hazy, clear = hazy.to(device), clear.to(device)

            # Ö´ÐÐÍÆÀí
            pred = sliding_window_inference(model, hazy, patch_size=256, overlap=32)

            # ¼ì²éÊÇ·ñÓÐ NaN
            has_nan = torch.isnan(pred).any().item()

            # Ç¿ÖÆÇåÀí NaN ÒÔ±ã¼ÆËãÖ¸±ê£¨½ö×÷¶Ô±È£©
            pred_clean = torch.nan_to_num(pred, nan=0.0, posinf=1.0)
            pred_clean = pred_clean.clamp(0.0, 1.0)

            psnr = calc_psnr(pred_clean, clear)
            ssim = calc_ssim(pred_clean, clear)

            print(f"Image: {name[0]}")
            print(f"  - Contains NaN: {has_nan}")
            print(f"  - Cleaned PSNR: {psnr:.4f}")
            print(f"  - Cleaned SSIM: {ssim:.4f}")
            print(f"  - Output Range: min={pred.min().item():.4f}, max={pred.max().item():.4f}")
            print("-" * 30)


if __name__ == "__main__":
    quick_val()