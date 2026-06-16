import os
import cv2
import numpy as np
from tqdm import tqdm

gt_dir = "SOTS/gt"
result_root = "SOTS/results"
models = ["DehazeFormer", "FFA-Net", "MSBDN", "GCA-Net", "SSPDehaze"]

def edge_map(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return edges / 255.0

def edge_preservation(gt_edge, pred_edge):
    # cosine similarity
    gt = gt_edge.flatten()
    pr = pred_edge.flatten()
    num = np.dot(gt, pr)
    den = np.linalg.norm(gt) * np.linalg.norm(pr) + 1e-8
    return num / den

results = {}

for model in models:
    model_dir = os.path.join(result_root, model)
    score_sum = 0.0
    count = 0

    for name in tqdm(os.listdir(gt_dir), desc=f"Edge-{model}"):
        gt_path = os.path.join(gt_dir, name)
        pred_path = os.path.join(model_dir, name)

        if not os.path.exists(pred_path):
            continue

        gt_img = cv2.imread(gt_path)
        pr_img = cv2.imread(pred_path)

        gt_edge = edge_map(gt_img)
        pr_edge = edge_map(pr_img)

        score = edge_preservation(gt_edge, pr_edge)
        score_sum += score
        count += 1

    results[model] = score_sum / count

print("\n=== Edge Preservation Index (higher is better) ===")
for k,v in results.items():
    print(f"{k}: {v:.4f}")
