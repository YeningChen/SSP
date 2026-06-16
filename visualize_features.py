import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

from models import MAE_DehazeFormer


# -------------------------
# Feature -> Heatmap
# -------------------------
def feature_to_heatmap(feat, target_size=None):
    heatmap = feat.mean(dim=1).squeeze(0)
    heatmap = F.relu(heatmap)

    heatmap -= heatmap.min()
    heatmap /= (heatmap.max() + 1e-8)

    if target_size is not None:
        heatmap = heatmap.unsqueeze(0).unsqueeze(0)
        heatmap = F.interpolate(
            heatmap,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )
        heatmap = heatmap.squeeze()

    return heatmap.cpu().numpy()


# -------------------------
# Overlay
# -------------------------
def overlay_heatmap(image, heatmap, alpha=0.5):
    heatmap_color = cv2.applyColorMap(
        np.uint8(255 * heatmap),
        cv2.COLORMAP_JET
    )
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB) / 255.0
    overlay = alpha * heatmap_color + (1 - alpha) * image
    return np.clip(overlay, 0, 1)


# -------------------------
# Batch visualization
# -------------------------
@torch.no_grad()
def visualize_sots_outdoor(
    hazy_dir="./data/SOTS/outdoor/hazy",
    ckpt_path="./checkpoints/OTS/model_best.pth",
    save_dir="./feature_vis_outdoor"
):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ===== Load model ONCE =====
    model = MAE_DehazeFormer(
        img_size=256,
        mae_patch=8,
        mae_embed=384,
        mae_depth=8,
        mae_heads=6
    ).to(device)

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    img_list = sorted(os.listdir(hazy_dir))

    print(f"[Info] Found {len(img_list)} images.")

    for name in img_list:
        img_path = os.path.join(hazy_dir, name)

        if not name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        print(f"Processing {name}")

        # 1. Load image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)
        img = img.astype(np.float32) / 255.0
        H, W, _ = img.shape

        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

        # 2. Forward
        res = model.forward_test(x)

        out = res["output"]
        p1, p2, p3 = res["p1"], res["p2"], res["p3"]

        # 3. Feature maps
        h1 = feature_to_heatmap(p1, (H, W))
        h2 = feature_to_heatmap(p2, (H, W))
        h3 = feature_to_heatmap(p3, (H, W))

        vis1 = overlay_heatmap(img, h1)
        vis2 = overlay_heatmap(img, h2)
        vis3 = overlay_heatmap(img, h3)

        out_img = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_img = np.clip(out_img, 0, 1)

        # 4. Plot & Save
        plt.figure(figsize=(16, 8))

        plt.subplot(2, 3, 1)
        plt.imshow(img)
        plt.title("Hazy Input")
        plt.axis("off")

        plt.subplot(2, 3, 2)
        plt.imshow(vis1)
        plt.title("SSP Shallow Feature (p1)")
        plt.axis("off")

        plt.subplot(2, 3, 3)
        plt.imshow(vis2)
        plt.title("SSP Middle Feature (p2)")
        plt.axis("off")

        plt.subplot(2, 3, 4)
        plt.imshow(out_img)
        plt.title("Dehazed Output")
        plt.axis("off")

        plt.subplot(2, 3, 5)
        plt.imshow(vis3)
        plt.title("SSP Deep Feature (p3)")
        plt.axis("off")

        plt.tight_layout()

        save_name = os.path.splitext(name)[0] + "_feature_vis.png"
        save_path = os.path.join(save_dir, save_name)
        plt.savefig(save_path, dpi=300)
        plt.close()

    print(f"[Done] All visualizations saved to {save_dir}")


# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    visualize_sots_outdoor(
        hazy_dir="./data/SOTS/indoor/hazy",
        ckpt_path="./checkpoints/ITS_v2/model_best.pth",
        save_dir="./feature_vis_indoor"
    )
