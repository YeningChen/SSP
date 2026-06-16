# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
# main_selfsupervised_dehaze.py
import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import timm
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler

from util.datasets import build_dataset
import models_mae
from engine_pretrain import train_one_epoch


def get_args_parser():
    parser = argparse.ArgumentParser('MAE Self-Supervised Dehazing Training', add_help=False)

    # ================================
    # Training settings
    # ================================
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--model', default='mae_vit_base_patch16', type=str)

    # ================================
    # Input / Mask settings
    # ================================
    parser.add_argument('--input_size', default=224, type=int)
    parser.add_argument('--mask_ratio', default=0.5, type=float)

    # ================================
    # Optimizer / LR settings
    # ================================
    parser.add_argument('--blr', type=float, default=0.0003)
    parser.add_argument('--lr', default=5e-5, type=float)
    parser.add_argument('--weight_decay', default=0.05, type=float)
    parser.add_argument('--beta1', default=0.9, type=float)
    parser.add_argument('--beta2', default=0.95, type=float)
    parser.add_argument('--warmup_epochs', default=10, type=int)
    parser.add_argument('--min_lr', default=1e-6, type=float)

    # ================================
    # Environment settings
    # ================================
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--num_workers', default=8, type=int)

    # ================================
    # Paths
    # ================================
    parser.add_argument('--data_path', default='./processed_dataset', type=str)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--output_dir', default='./output_mae_dehaze', type=str)
    parser.add_argument('--log_dir', default='./output_mae_dehaze', type=str)
    parser.add_argument('--resume', default='', help='resume from checkpoint')

    # ================================
    # Distributed
    # ================================
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument('--clip_grad', type=float, default=1.0)

    return parser


def main(args):
    args.distributed = False

    print("\n" + "=" * 60)
    print("?? Fire-Smoke MAE Dehazing Self-Supervised Training Start")
    print("=" * 60)
    print("Job directory:", os.path.dirname(os.path.realpath(__file__)))
    print(f"{args}".replace(', ', ',\n'))

    device = torch.device(args.device)

    # Set random seed
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # ================================
    # Dataset & Loader
    # ================================
    dataset_train = build_dataset(is_train=True, args=args)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    # ================================
    # Model
    # ================================
    model = models_mae.__dict__[args.model]()
    model.to(device)
    model_without_ddp = model
    print("Model =", model_without_ddp)

    # ================================
    # Optimizer
    # ================================
    if args.lr is None:
        args.lr = args.blr * args.batch_size * misc.get_world_size() / 256

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay
    )

    # ================================
    # Mixed precision scaler
    # ================================
    loss_scaler = NativeScaler()

    # ================================
    # Resume from checkpoint
    # ================================
    output_dir = Path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if args.resume:
        misc.load_model(
            args=args, model_without_ddp=model_without_ddp,
            optimizer=optimizer, loss_scaler=loss_scaler
        )

    # ================================
    # TensorBoard
    # ================================
    log_writer = SummaryWriter(log_dir=args.log_dir) if args.log_dir else None

    print(f"\n?? Start training for {args.epochs} epochs\n")
    start_time = time.time()

    # ================================
    # Training Loop
    # ================================
    best_loss = float("inf")

    for epoch in range(args.epochs):

        # -------- Train --------
        train_stats = train_one_epoch(
            model, data_loader_train,
            optimizer, device, epoch,
            loss_scaler, log_writer, args
        )

        current_loss = train_stats["loss"]

        # -------- Save Best Model --------
        if current_loss < best_loss:
            best_loss = current_loss
            print(f"?? New BEST model at epoch {epoch}, loss = {current_loss:.6f}")

            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp,
                optimizer=optimizer, loss_scaler=loss_scaler, epoch=epoch,
                is_best=True
            )

        # -------- Save Periodic Checkpoints --------
        save_periodic = ((epoch + 1) % 50 == 0)
        save_last = ((epoch + 1) == args.epochs)

        if save_periodic or save_last:
            print(f"?? Saving checkpoint at epoch {epoch}")
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp,
                optimizer=optimizer, loss_scaler=loss_scaler, epoch=epoch,
                is_best=False
            )

        # -------- Logging --------
        if misc.is_main_process():
            log_stats = {**{f"train_{k}": v for k, v in train_stats.items()},
                         "epoch": epoch}

            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    # ================================
    # End of Training
    # ================================
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f"\n?? Training finished in {total_time_str}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('MAE Self-Supervised Dehazing Training', parents=[get_args_parser()])
    args = parser.parse_args()

    args.clip_grad = args.clip_grad if args.clip_grad is not None else 1.0
    args.lr = args.lr if args.lr else 5e-5
    args.fp16 = True

    main(args)
