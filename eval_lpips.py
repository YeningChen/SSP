import os
import torch
import lpips
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm

# ---------------- config ----------------
gt_dir = "SOTS/gt"
result_root = "SOTS/results"

models = ["DehazeFormer", "FFA-Net", "MSBDN", "GCA-Net", "SSPDehaze"]
device = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------

transform = T.Compose([
    T.Resize((256,256)),
    T.ToTensor(),
])

loss_fn = lpips.LPIPS(net='alex').to(device)  # alex / vgg / squeeze

def load_img(path):
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0).to(device)

results = {}

for model in models:
    model_dir = os.path.join(result_root, model)
    lpips_sum = 0.0
    count = 0

    for name in tqdm(os.listdir(gt_dir), desc=f"LPIPS-{model}"):
        gt_path = os.path.join(gt_dir, name)
        pred_path = os.path.join(model_dir, name)

        if not os.path.exists(pred_path):
            continue

        gt = load_img(gt_path)
        pred = load_img(pred_path)

        with torch.no_grad():
            d = loss_fn(gt, pred)
            lpips_sum += d.item()
            count += 1

    results[model] = lpips_sum / count

print("\n=== LPIPS Results (lower is better) ===")
for k,v in results.items():
    print(f"{k}: {v:.4f}")
