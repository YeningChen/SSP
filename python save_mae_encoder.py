import torch

ckpt = torch.load('./output_mae_dehaze/checkpoint-399.pth', map_location='cpu')
state_dict = ckpt['model']

# ½ö±£Áô encoder ²¿·Ö£¨ÒÔ "encoder." ¿ªÍ·£©
encoder_dict = {k.replace('encoder.', ''): v for k, v in state_dict.items() if k.startswith('encoder.')}

torch.save(encoder_dict, './mae_encoder_only-399.pth')
print("Saved encoder weights to ./mae_encoder_only.pth")
