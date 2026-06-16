import torch

# 加载MAE域训练模型
mae_ckpt_path = 'output_mae_dehaze/mask_ratio_50/checkpoint-399.pth'
checkpoint = torch.load(mae_ckpt_path, map_location='cpu')

# 提取Encoder权重
encoder_weights = {k.replace("module.encoder.", ""): v
                   for k, v in checkpoint['model'].items()
                   if k.startswith("encoder.") or k.startswith("module.encoder.")}

# 保存为新文件
torch.save(encoder_weights, 'mae_encoder_only.pth')
print("MAE encoder weights saved to mae_encoder_only.pth")