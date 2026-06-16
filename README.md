1\MAE train code:
RESIDE-6K:
python train1.py \
    --data_root ./data/RESIDE-6K \
    --patch_size 256 \
    --epochs 100 \
    --val_hazy ./data/RESIDE-6K/test/hazy \
    --val_clear ./data/RESIDE-6K/test/GT \
    --encoder_type transformer \
    --use_ssp \
    --freeze_ssp
    --use_residual_injection \ \
    --eval_every 5
    --encoder_type mlp
ITS:
python train.py \
  --data_root ./data \
  --patch_size 256 \
  --mae_patch 8 \
  --eval_overlap 64 \
  --batch_size 6 \
  --epochs 200 \
  --eval_every 5 \
  --val_hazy ./data/SOTS/indoor/hazy \
  --val_clear ./data/SOTS/indoor/GT 

  --resume ./checkpoints/model_best.pth

OTS:
python train.py \
  --data_root ./data \
  --batch_size 6 \
  --epochs 100 \
  --eval_every 1 \
  --lr 2e-4 \
  --patch_size 256 \
  --mae_patch 8 \
  --resume ./checkpoints/model_epoch_36.pth \
  --val_hazy ./data/SOTS/outdoor

all阶段：

python train.py \
   --data_root ./data \
   --batch_size 6 \
   --epochs 60 \
   --eval_every 1 \
   --lr 2e-5 \
   --patch_size 256 \
   --mae_patch 8 \
   --val_hazy ./data/SOTS/outdoor \
  --resume ./checkpoints/model_epoch_20.pth \
   --num_workers 4




test

jisuan daxiao

calc_complexity.py

xiaorongshiyan
python train.py \
    --data_root ./data/RESIDE-6K \
    --val_hazy ./data/RESIDE-6K/test/hazy \
    --val_clear ./data/RESIDE-6K/test/GT \
    --encoder_type none
