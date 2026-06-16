# train.py
import os, time
import torch
from torch.utils.data import DataLoader
from models import get_model     # uses your canvas models.py
from dataset import PairedDehazeDataset
from config import cfg
from losses import l1_loss, ssim
from utils import save_checkpoint, tensor_to_image, psnr
import torch.optim as optim
from torchvision.utils import make_grid

def unnormalize(t):
    mean = torch.tensor([0.485,0.456,0.406], device=t.device).view(1,3,1,1)
    std = torch.tensor([0.229,0.224,0.225], device=t.device).view(1,3,1,1)
    return t * std + mean

def train():
    device = cfg.device
    model = get_model(img_size=cfg.img_size).to(device)

    train_ds = PairedDehazeDataset(cfg.train_hazy, cfg.train_clear, img_size=cfg.img_size, augment=True)
    val_ds = PairedDehazeDataset(cfg.val_hazy, cfg.val_clear, img_size=cfg.img_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    start_epoch = 0
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        start_epoch = ck.get('epoch', 0)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.startswith("cuda")))

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        for i, (hazy, clear, _) in enumerate(train_loader):
            hazy = hazy.to(device)
            clear = clear.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.startswith("cuda"))):
                out = model(hazy)     # model returns denoised (should be in same normalization as input)
                loss = l1_loss(out, clear)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            if (i+1) % 50 == 0:
                print(f"Epoch {epoch+1} Iter {i+1}/{len(train_loader)} loss={running_loss/(i+1):.4f}")

        scheduler.step()
        epoch_time = time.time()-t0
        print(f"Epoch {epoch+1} done. time {epoch_time:.1f}s train_loss={running_loss/len(train_loader):.4f}")

        # validation
        model.eval()
        val_loss = 0.0
        val_psnr = 0.0
        val_ssim = 0.0
        with torch.no_grad():
            for j, (hazy, clear, names) in enumerate(val_loader):
                hazy = hazy.to(device)
                clear = clear.to(device)
                out = model(hazy)
                loss = l1_loss(out, clear)
                val_loss += loss.item()

                # compute PSNR/SSIM on unnormalized [0,1]
                pred_u = unnormalize(out)
                tar_u = unnormalize(clear)
                val_psnr += psnr(pred_u, tar_u)
                # ssim expects [0,1] tensors
                from losses import ssim as ssim_func
                val_ssim += ssim_func(pred_u, tar_u).item()

                # save first batch images for quick visual check
                if j==0:
                    import os
                    os.makedirs(cfg.save_dir, exist_ok=True)
                    grid = make_grid(torch.cat([hazy.cpu(), out.cpu(), clear.cpu()], dim=0), nrow=cfg.batch_size)
                    vutils.save_image(grid, os.path.join(cfg.save_dir, f"epoch_{epoch+1}_vis.png"))

        nval = len(val_loader)
        print(f"VAL epoch {epoch+1}: loss={val_loss/nval:.4f}, psnr={val_psnr/nval:.2f}, ssim={val_ssim/nval:.4f}")

        # save checkpoint
        if (epoch+1) % cfg.save_every == 0 or epoch==cfg.epochs-1:
            ck = {'epoch': epoch+1, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()}
            save_checkpoint(ck, cfg.save_dir, f"ckpt_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train()