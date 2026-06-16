#!/usr/bin/env python3
# evaluate_dehaze.py
# Evaluate a trained MAE dehaze model.
# Usage examples at the end of this file.

import os
import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

import torchvision.transforms as T
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

# Optional libraries for no-reference IQA; use if installed
_have_piq = True
try:
    import piq
except Exception:
    _have_piq = False

# ---------- helper functions ----------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def denormalize(tensor):
    """Denormalize tensor in [C,H,W] or [B,C,H,W] from ImageNet normalization to [0,1]."""
    if tensor.dim() == 4:
        t = tensor.clone().cpu()
        mean = torch.tensor(IMAGENET_MEAN, device=t.device).view(1,3,1,1)
        std = torch.tensor(IMAGENET_STD, device=t.device).view(1,3,1,1)
        t = t * std + mean
        return torch.clamp(t, 0.0, 1.0)
    elif tensor.dim() == 3:
        t = tensor.clone().cpu()
        mean = torch.tensor(IMAGENET_MEAN, device=t.device).view(3,1,1)
        std = torch.tensor(IMAGENET_STD, device=t.device).view(3,1,1)
        t = t * std + mean
        return torch.clamp(t, 0.0, 1.0)
    else:
        return tensor

def tensor_to_numpy_img(tensor):
    """tensor: C,H,W in [0,1] -> H,W,C float32"""
    t = tensor.detach().cpu().numpy()
    if t.shape[0] == 3:
        t = np.transpose(t, (1,2,0))
    return (t * 255.0).astype(np.uint8)

def load_image_as_tensor(path, size):
    img = Image.open(path).convert("RGB")
    transform = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    return transform(img)

# ---------- main evaluation ----------
def evaluate_model(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # import model factory
    import models_mae
    model = models_mae.__dict__[args.model]()
    # load checkpoint if provided
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location='cpu')
        # handle if saved dict contains 'model' or state_dict directly
        if isinstance(ck, dict) and 'model' in ck:
            state = ck['model']
        elif isinstance(ck, dict) and 'state_dict' in ck:
            state = ck['state_dict']
        else:
            state = ck
        # strip 'module.' if present
        new_state = {}
        for k,v in state.items():
            nk = k.replace('module.', '')
            new_state[nk] = v
        model.load_state_dict(new_state, strict=False)
    model.to(device)
    model.eval()

    size = args.input_size

    # build datasets list
    img_dir = Path(args.data_path) / 'val' / 'images'
    gt_dir = Path(args.data_path) / 'val' / 'masks'  # optional, for region metrics, not GT image
    gt_img_dir = Path(args.data_path) / 'val' / 'gt'  # optional: paired ground-truth clear images (if exist)

    image_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in ('.jpg','.png','.jpeg','bmp')])
    print(f"Found {len(image_files)} validation images.")

    # prepare output dir
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_vis_dir = out_dir / "vis"
    save_vis_dir.mkdir(exist_ok=True)

    psnr_list = []
    ssim_list = []
    niqe_list = []
    brisque_list = []

    for p in tqdm(image_files):
        img_t = load_image_as_tensor(str(p), size).unsqueeze(0).to(device)  # [1,3,H,W]
        # try to get mask (if exists)
        mask_path = gt_dir / p.name
        mask_tensor = None
        if mask_path.exists():
            mask_pil = Image.open(mask_path).convert("L").resize((size,size))
            mask_tensor = (np.array(mask_pil) > 128).astype(np.uint8)  # HxW

        with torch.no_grad():
            # try forward_dehaze if implemented, otherwise fallback to model(img)
            if hasattr(model, 'forward_dehaze'):
                out = model.forward_dehaze(img_t, mask=None if args.use_mask is False else None, mask_ratio=args.mask_ratio)
                # forward_dehaze may return (dehazed, residual, maskpatch)
                if isinstance(out, (tuple,list)):
                    dehazed = out[0]
                elif isinstance(out, torch.Tensor):
                    dehazed = out
                else:
                    raise RuntimeError("Unknown return from forward_dehaze")
            else:
                # fallback: get prediction from MAE linear decoder and reconstruct image
                out_all = model(img_t, mask_ratio=args.mask_ratio)
                # model may return (loss, pred, mask) or (pred, mask)
                if isinstance(out_all, (tuple,list)) and len(out_all) >= 2:
                    maybe_pred = out_all[1]
                    # need unpatchify (model may implement unpatchify) - try to call model.unpatchify
                    if hasattr(model, 'unpatchify'):
                        pred_images = model.unpatchify(maybe_pred)
                        dehazed = torch.clamp(img_t + pred_images, 0.0, 1.0)
                    else:
                        # if not available, just use input (best-effort)
                        dehazed = img_t
                elif isinstance(out_all, torch.Tensor):
                    dehazed = out_all
                else:
                    dehazed = img_t

        dehazed_den = denormalize(dehazed)[0]  # [3,H,W] in [0,1]
        inp_den = denormalize(img_t)[0]

        # save visualization side-by-side
        inp_np = tensor_to_numpy_img(inp_den)
        out_np = tensor_to_numpy_img(dehazed_den)
        vis = np.concatenate([inp_np, out_np], axis=1)
        Image.fromarray(vis).save(save_vis_dir / f"{p.stem}_vis.png")

        # if paired GT clear image exists, compute PSNR/SSIM
        gt_img_path = gt_img_dir / p.name
        if gt_img_path.exists():
            gt_img = Image.open(gt_img_path).convert("RGB").resize((size,size))
            gt_np = np.asarray(gt_img).astype(np.uint8)
            psnr = compare_psnr(gt_np, out_np, data_range=255)
            ssim = compare_ssim(gt_np, out_np, multichannel=True, data_range=255)
            psnr_list.append(psnr)
            ssim_list.append(ssim)

        # no-reference IQA (optional)
        if _have_piq:
            try:
                # NIQE via piq.niqe expects tensors in [0,1] float32 (B,C,H,W)
                b_out = torch.from_numpy(out_np.transpose(2,0,1)).unsqueeze(0).float() / 255.0
                niqe_val = piq.niqe(b_out, data_range=1.0).item()
                niqe_list.append(niqe_val)
            except Exception:
                pass

    # Aggregate & print
    print("\n=== Evaluation results ===")
    if len(psnr_list) > 0:
        print(f"PSNR mean: {np.mean(psnr_list):.4f}, std: {np.std(psnr_list):.4f} (n={len(psnr_list)})")
    else:
        print("No paired GT images found -> PSNR/SSIM skipped")

    if len(ssim_list) > 0:
        print(f"SSIM mean: {np.mean(ssim_list):.4f}, std: {np.std(ssim_list):.4f}")

    if len(niqe_list) > 0:
        print(f"NIQE mean: {np.mean(niqe_list):.4f}, std: {np.std(niqe_list):.4f}")

    print(f"Saved visualizations to: {save_vis_dir}")
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MAE dehaze model")
    parser.add_argument("--data_path", type=str, default="./processed_dataset", help="datasets root with val/images and optional val/gt")
    parser.add_argument("--checkpoint", type=str, default="", help="path to checkpoint .pth")
    parser.add_argument("--model", type=str, default="mae_vit_base_patch16", help="model factory name in models_mae")
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--mask_ratio", type=float, default=0.75)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="./eval_out")
    parser.add_argument("--use_mask", action="store_true", help="whether to pass masks to forward_dehaze (not implemented by default)")
    args = parser.parse_args()
    evaluate_model(args)
