import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.utils as vutils
from PIL import Image
import os
from models import MAE_DehazeFormer   # ¡û È·±£Â·¾¶ÕýÈ·

# ============================================================
# Utility: Convert feature map ¡ú save as grid image
# ============================================================
def save_feature_map(tensor, save_path, normalize=True):
    """
    tensor: (B, C, H, W)
    """
    t = tensor.detach().cpu()
    if t.ndim == 4:
        # È¡Ç° 64 channel
        c = min(64, t.shape[1])
        grid = vutils.make_grid(t[:, :c, :, :], nrow=8, normalize=normalize)
        vutils.save_image(grid, save_path)
    elif t.ndim == 3:
        vutils.save_image(t, save_path)
    else:
        print("cannot save tensor shape:", t.shape)


# ============================================================
# Hook registration
# ============================================================
features = {}

def hook_fn(name):
    def fn(m, inp, out):
        features[name] = out
    return fn

def register_hooks(model):
    # -------------------------
    # MAE (ViT) encoder hooks
    # -------------------------
    for i, blk in enumerate(model.mae.blocks):
        blk.register_forward_hook(hook_fn(f"mae_block_{i}"))

    model.mae.patch_embed.register_forward_hook(hook_fn("mae_patch_embed"))

    # -------------------------
    # multi-scale (s1, s2, s3)
    # -------------------------
    model.project_s1.register_forward_hook(hook_fn("proj_s1"))
    model.project_s2.register_forward_hook(hook_fn("proj_s2"))
    model.project_s3.register_forward_hook(hook_fn("proj_s3"))

    # -------------------------
    # DehazeFormer decoder hooks
    # -------------------------
    model.dehaze.layer1.register_forward_hook(hook_fn("layer1"))
    model.dehaze.layer2.register_forward_hook(hook_fn("layer2"))
    model.dehaze.layer3.register_forward_hook(hook_fn("layer3"))
    model.dehaze.layer4.register_forward_hook(hook_fn("layer4"))
    model.dehaze.layer5.register_forward_hook(hook_fn("layer5"))

    model.dehaze.patch_embed.register_forward_hook(hook_fn("dz_patch_embed"))
    model.dehaze.patch_merge1.register_forward_hook(hook_fn("patch_merge1"))
    model.dehaze.patch_merge2.register_forward_hook(hook_fn("patch_merge2"))
    model.dehaze.patch_split1.register_forward_hook(hook_fn("patch_split1"))
    model.dehaze.patch_split2.register_forward_hook(hook_fn("patch_split2"))

    model.dehaze.fusion1.register_forward_hook(hook_fn("fusion1"))
    model.dehaze.fusion2.register_forward_hook(hook_fn("fusion2"))

    model.dehaze.patch_unembed.register_forward_hook(hook_fn("patch_unembed"))


# ============================================================
# Run once and export all internal maps
# ============================================================
def run_visualize(model_path, image_path, save_dir="viz_out"):
    os.makedirs(save_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------------------------------------
    # Load model
    # -------------------------------------
    model = MAE_DehazeFormer()
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    # register hooks
    register_hooks(model)

    # -------------------------------------
    # Load and preprocess image
    # -------------------------------------
    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor()
    ])
    img = Image.open(image_path).convert("RGB")
    inp = tf(img).unsqueeze(0).to(device)

    # -------------------------------------
    # Run model once
    # -------------------------------------
    with torch.no_grad():
        out = model(inp)

    # save input/output
    vutils.save_image(inp, os.path.join(save_dir, "input.png"))
    vutils.save_image(out, os.path.join(save_dir, "output.png"))

    # ============================================================
    # Save all captured feature maps
    # ============================================================
    for name, fmap in features.items():
        save_path = os.path.join(save_dir, f"{name}.png")
        save_feature_map(fmap, save_path)
        print(f"[saved] {name} ¡ú {save_path}")

    print("All visualizations saved to:", save_dir)


if __name__ == "__main__":
    run_visualize(
        model_path="./checkpoints/model_final.pth",   # ¡û ÄãµÄÈ¨ÖØ
        image_path="./data/RESIDE-6K/val/hazy/0036_1_0.08.jpg",                    # ¡û µ¥ÕÅÍ¼
        save_dir="visualize_results"
    )