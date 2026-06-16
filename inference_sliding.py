# inference_sliding.py
import os
import argparse
from PIL import Image
from glob import glob
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image

from models import MAE_DehazeFormer

def is_image_file(filename):
    extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
    return any(filename.lower().endswith(ext) for ext in extensions)

@torch.no_grad()
def sliding_inference(model, img_tensor, device, window_size=256, overlap=64):
    # re-use same function as train file; ensure model on device
    model.eval()
    img_tensor = img_tensor.to(device).unsqueeze(0)  # (1,C,H,W)
    _, C, H, W = img_tensor.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    img_pad = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')
    Hp, Wp = img_pad.shape[2], img_pad.shape[3]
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
            patch = img_pad[:, :, y:y+window_size, x:x+window_size]
            out_patch = model(patch)
            output[:, :, y:y+window_size, x:x+window_size] += out_patch
            weight[:, :, y:y+window_size, x:x+window_size] += 1.0

    output = output / weight
    output = output[:, :, :H, :W]
    return output.squeeze(0).cpu()

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MAE_DehazeFormer(img_size=args.patch_size, mae_patch=args.mae_patch, mae_embed=args.mae_embed, mae_depth=args.mae_depth, mae_heads=args.mae_heads)
    model = model.to(device)

    # load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and ("model" in ckpt or "state_dict" in ckpt):
        st = ckpt.get("model", ckpt.get("state_dict", None))
        model.load_state_dict(st)
    else:
        model.load_state_dict(ckpt)

    os.makedirs(args.out_dir, exist_ok=True)

    files = []
    if os.path.isdir(args.input):
        files = sorted([p for p in glob(os.path.join(args.input, "*")) if is_image_file(p)])
    elif is_image_file(args.input):
        files = [args.input]
    else:
        raise RuntimeError("Invalid input path")

    to_tensor = transforms.ToTensor()
    for p in files:
        img = Image.open(p).convert("RGB")
        t = to_tensor(img)
        out = sliding_inference(model, t, device, window_size=args.patch_size, overlap=args.overlap)
        out = torch.clamp(out, 0., 1.)
        save_image(out, os.path.join(args.out_dir, os.path.basename(p)))
        print("Saved:", os.path.join(args.out_dir, os.path.basename(p)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="image or folder")
    parser.add_argument("--out_dir", default="./inference_out")
    parser.add_argument("--checkpoint", required=True, help="path to checkpoint .pth")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--mae_patch", type=int, default=8)
    parser.add_argument("--mae_embed", type=int, default=768)
    parser.add_argument("--mae_depth", type=int, default=12)
    parser.add_argument("--mae_heads", type=int, default=12)
    args = parser.parse_args()
    main(args)
