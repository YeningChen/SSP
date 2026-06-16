# engine.py (Adapted to new MAEDehaze that predicts residual and optional mask conditioning)
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from utils import save_comparison_grid, ssim
from torch.cuda.amp import autocast, GradScaler
from torchvision import models

# ------------------------------------------------------------
# Perceptual Loss (VGG) - kept but used only when enough masked pixels
# ------------------------------------------------------------
class VGGPerceptualLoss(torch.nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.blocks = torch.nn.Sequential(*list(vgg[:16])).eval().to(device)  # relu3_3
        for p in self.blocks.parameters():
            p.requires_grad = False

    def forward(self, x, y):
        # expect x,y in [0,1]
        x = torch.clamp(x, 0.0, 1.0)
        y = torch.clamp(y, 0.0, 1.0)
        fx = self.blocks(x)
        fy = self.blocks(y)
        return F.l1_loss(fx, fy)


# instantiate (will move to device later if necessary)
_perc_loss = None


# ------------------------------------------------------------
# Loss: compute only on smoke region (masked pixels)
# ------------------------------------------------------------
def compute_loss_on_smoke(pred, target, smoke_mask, use_ssim=True, use_perc=True, device='cuda'):
    """
    pred, target: [B,3,H,W]
    target ÊÇ pseudo-target (·ÇÎíÇø = Ô­Í¼£¬ÎíÇø = 0)
    smoke_mask: [B,1,H,W]
    """

    pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0)
    pred = torch.clamp(pred, 0.0, 1.0)
    target = torch.clamp(target, 0.0, 1.0)

    # reshape mask if needed
    if smoke_mask.dim() == 3:
        smoke_mask = smoke_mask.unsqueeze(1)
    mask = (smoke_mask > 0.5).float()

    masked_pixels = mask.sum()
    if masked_pixels < 1.0:
        return F.l1_loss(pred, target)

    C = pred.shape[1]
    # basic L1 on smoke region
    l1_map = torch.abs(pred - target) * mask
    l1_loss = l1_map.sum() / (masked_pixels * C + 1e-6)

    loss = l1_loss
    # ------------------------------------------------------------------
    # ? NEW: ¸ßÆµÎÆÀíËðÊ§£¨High-frequency Consistency Loss£©
    # ------------------------------------------------------------------
    # produce high-frequency via Laplacian (or Gaussian blur difference)
    lap_kernel = torch.tensor([[0, -1, 0],
                               [-1, 4, -1],
                               [0, -1, 0]], dtype=torch.float32, device=device).view(1,1,3,3)

    # expand kernel to 3 channels
    lap_kernel = lap_kernel.repeat(3,1,1,1)

    pred_hf = F.conv2d(pred, lap_kernel, padding=1, groups=3)
    target_hf = F.conv2d(target, lap_kernel, padding=1, groups=3)

    # high-frequency L1 only on smoke region
    hf_loss = torch.abs(pred_hf - target_hf) * mask
    hf_loss = hf_loss.sum() / (masked_pixels * 3 + 1e-6)

    # ¼ÓÈ¨¼ÓÈë£¨È¨ÖØ¿Éµ÷£¬½¨Òé 0.2£©
    loss = loss + 0.2 * hf_loss
    # ------------------------------------------------------------------

    # SSIM on masked region
    if masked_pixels >= 512 and use_ssim:
        try:
            ssim_val = ssim(pred * mask, target * mask)
            loss = loss + 0.08 * (1.0 - ssim_val)
        except:
            pass

    # perceptual loss (small)
    if masked_pixels >= 512 and use_perc:
        global _perc_loss
        if _perc_loss is None:
            _perc_loss = VGGPerceptualLoss(device=device)
        try:
            perc = _perc_loss(pred * mask, target * mask)
            loss = loss + 0.005 * perc
        except:
            pass

    loss = torch.nan_to_num(loss, nan=0.0, posinf=1e3, neginf=0.0)
    return loss


# ------------------------------------------------------------
# Train one epoch: feed full input, compute pseudo target & loss on smoke region
# ------------------------------------------------------------
def train_one_epoch(model, dataloader, optimizer, device, args, scaler: GradScaler):
    """
    model: should accept model(img, smoke_mask=None) and return clean image in [0,1]
    args: must contain args.amp (bool)
    scaler: GradScaler or None
    """
    model.train()
    total_loss = 0.0
    n_samples = 0

    for batch in tqdm(dataloader, desc="Train"):
        imgs = batch['image'].to(device)          # [B,3,H,W], float 0-1
        smoke = batch['smoke_mask'].to(device)    # [B,1,H,W]
        # flame may exist but not used here

        # construct pseudo-target: non-smoke area kept as-is, smoke area will be predicted
        pseudo_target = imgs * (1.0 - smoke)

        optimizer.zero_grad()

        # forward (optionally pass smoke as conditioning)
        with autocast(enabled=(hasattr(args, 'amp') and args.amp)):
            try:
                preds = model(imgs, smoke_mask=smoke)
            except TypeError:
                # model may not accept smoke_mask arg; fallback to model(imgs)
                preds = model(imgs)

            # compute loss only on smoke region comparing to pseudo_target
            loss = compute_loss_on_smoke(preds, pseudo_target, smoke, use_ssim=True, use_perc=False, device=device)

        # check nan/inf
        if torch.isnan(loss) or torch.isinf(loss):
            print("??  Skipping batch due to NaN/Inf loss")
            continue

        # backward step with/without scaler
        if scaler is not None:
            scaler.scale(loss).backward()

            # unscale gradients before clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        n_samples += bs

    if n_samples == 0:
        return 0.0
    return total_loss / n_samples


# ------------------------------------------------------------
# Validation & Save comparisons
# ------------------------------------------------------------
def validate_and_save(model, dataset, device, args, epoch):
    model.eval()
    n = min(len(dataset), 8)
    samples = [dataset[i] for i in range(n)]

    imgs = torch.stack([s['image'] for s in samples]).to(device)
    smoke = torch.stack([s['smoke_mask'] for s in samples]).to(device)
    flame = torch.stack([s['flame_mask'] for s in samples]).to(device)

    # masked input for visualization (what model "sees" if you used masked input in earlier versions)
    masked_imgs = imgs * (1.0 - smoke)

    with torch.no_grad():
        try:
            preds = model(imgs, smoke_mask=smoke)
        except TypeError:
            preds = model(imgs)

    # save grid: inputs (original), preds, smoke, flame
    save_dir = os.path.join(args.output_dir, 'comparison')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"comparison_epoch_{epoch}.png")
    save_comparison_grid(save_path, imgs.cpu(), preds.cpu(), smoke.cpu(), flame.cpu())
    print(f"[VAL] Saved ¡ú {save_path}")
