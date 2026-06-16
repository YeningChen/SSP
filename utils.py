# utils.py
import torch
import os
import math
import torchvision.utils as vutils
from PIL import Image
import numpy as np

def save_checkpoint(state, save_dir, name):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, name)
    torch.save(state, path)
    return path

def load_checkpoint(path, model=None, optimizer=None):
    ck = torch.load(path, map_location='cpu')
    if model is not None:
        model.load_state_dict(ck['model_state_dict'], strict=False)
    if optimizer is not None and 'optimizer_state_dict' in ck:
        optimizer.load_state_dict(ck['optimizer_state_dict'])
    return ck

def tensor_to_image(tensor, unnormalize=True):
    # tensor: CxHxW or BxCxHxW in [-inf,inf] normalized with imagenet mean/std
    if tensor.dim() == 4:
        tensor = tensor[0]
    t = tensor.detach().cpu()
    if unnormalize:
        mean = torch.tensor([0.485,0.456,0.406]).view(-1,1,1)
        std = torch.tensor([0.229,0.224,0.225]).view(-1,1,1)
        t = t * std + mean
    t = t.clamp(0,1)
    arr = (t.numpy().transpose(1,2,0)*255).astype('uint8')
    return Image.fromarray(arr)

def psnr(pred, target, max_val=1.0):
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(max_val / math.sqrt(mse.item()))