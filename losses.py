# losses.py ¡ª Stable Supervised Dehazing Loss (ITS / OTS)

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# -------------------------------------------------
# L1
# -------------------------------------------------
def l1_loss(pred, target):
    return F.l1_loss(pred, target)


# -------------------------------------------------
# SSIM (stable version)
# -------------------------------------------------
def gaussian(window_size, sigma):
    gauss = torch.tensor([
        math.exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()

def create_window(window_size, channel, device):
    _1D = gaussian(window_size, 1.5).to(device).unsqueeze(1)
    _2D = _1D @ _1D.t()
    window = _2D.unsqueeze(0).unsqueeze(0)
    return window.expand(channel, 1, window_size, window_size).contiguous()

def ssim_loss(pred, target, window_size=11, eps=1e-6):
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)

    _, c, _, _ = pred.size()
    window = create_window(window_size, c, pred.device)

    mu1 = F.conv2d(pred, window, padding=window_size // 2, groups=c)
    mu2 = F.conv2d(target, window, padding=window_size // 2, groups=c)

    sigma1 = F.conv2d(pred * pred, window, padding=window_size // 2, groups=c) - mu1 ** 2
    sigma2 = F.conv2d(target * target, window, padding=window_size // 2, groups=c) - mu2 ** 2
    sigma12 = F.conv2d(pred * target, window, padding=window_size // 2, groups=c) - mu1 * mu2

    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1 + sigma2 + C2) + eps)

    return 1.0 - ssim_map.mean()


# -------------------------------------------------
# Perceptual (VGG16, fp32 safe)
# -------------------------------------------------
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_FEATURES).features[:16]
        self.features = vgg.eval()
        self.features.requires_grad_(False)

    def normalize(self, x):
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def forward(self, pred, target):
        # force fp32 for stability
        pred = pred.float()
        target = target.float()

        feats_pred = self.features(self.normalize(pred))
        feats_gt = self.features(self.normalize(target))
        return F.l1_loss(feats_pred, feats_gt)


# -------------------------------------------------
# LPIPS (correct range + fp32)
# -------------------------------------------------
class LPIPSLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import lpips
        self.net = lpips.LPIPS(net='alex').eval()
        self.net.requires_grad_(False)

    def forward(self, pred, target):
        # LPIPS expects [-1, 1]
        pred = (pred.clamp(0, 1) * 2 - 1).float()
        target = (target.clamp(0, 1) * 2 - 1).float()
        return self.net(pred, target).mean()


# -------------------------------------------------
# Combined Loss (for ablation)
# -------------------------------------------------
class CombinedLoss(nn.Module):
    def __init__(self, w_l1=1.0, w_ssim=0.0, w_per=0.0, w_lpips=0.0):
        super().__init__()
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_per = w_per
        self.w_lpips = w_lpips

        self.per = VGGPerceptualLoss() if w_per > 0 else None
        self.lpips = LPIPSLoss() if w_lpips > 0 else None

    def forward(self, pred, target):
        loss_l1 = l1_loss(pred, target)
        loss_ssim = ssim_loss(pred, target) if self.w_ssim > 0 else torch.tensor(0.0, device=pred.device)
        loss_per = self.per(pred, target) if self.per else torch.tensor(0.0, device=pred.device)
        loss_lpips = self.lpips(pred, target) if self.lpips else torch.tensor(0.0, device=pred.device)

        total = (
            self.w_l1 * loss_l1 +
            self.w_ssim * loss_ssim +
            self.w_per * loss_per +
            self.w_lpips * loss_lpips
        )

        return total, {
            "l1": loss_l1.detach(),
            "ssim": loss_ssim.detach(),
            "per": loss_per.detach(),
            "lpips": loss_lpips.detach()
        }