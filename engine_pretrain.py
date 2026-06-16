import math
import sys
from typing import Iterable

import torch
import util.misc as misc
import util.lr_sched as lr_sched


def train_one_epoch(
        model: torch.nn.Module,
        data_loader: Iterable,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        epoch: int,
        loss_scaler,
        log_writer=None,
        args=None):

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f"Epoch: [{epoch}]"
    print_freq = 20

    optimizer.zero_grad()

    for batch_idx, (samples, smoke_mask) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # Learning rate scheduling per iteration
        lr_sched.adjust_learning_rate(optimizer, epoch + batch_idx / len(data_loader), args)

        samples = samples.to(device, non_blocking=True)
        smoke_mask = smoke_mask.to(device, non_blocking=True)

        # forward MAE
        with torch.cuda.amp.autocast(enabled=args.fp16):
            loss, pred, mask = model(samples, mask=smoke_mask, mask_ratio=args.mask_ratio)

        loss_value = loss.item()

        # ====== NaN Protection =======
        if not math.isfinite(loss_value):
            print("NaN detected!")
            print("Samples min/max:", samples.min().item(), samples.max().item())
            print("Pred min/max:", pred.min().item(), pred.max().item())
            print("Mask ratio:", args.mask_ratio)
            continue  # ? skip this batch but do NOT stop training

        # backward
        optimizer.zero_grad()
        loss_scaler(loss, optimizer, clip_grad=args.clip_grad, parameters=model.parameters())
        torch.cuda.synchronize()

        # logging
        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # sync metrics
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
