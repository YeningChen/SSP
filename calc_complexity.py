import torch
from thop import profile, clever_format

from models import MAE_DehazeFormer

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ===== ÓëÑµÁ·±£³ÖÒ»ÖÂ =====
    img_size = 256
    mae_patch = 8
    mae_embed = 768
    mae_depth = 12
    mae_heads = 12

    model = MAE_DehazeFormer(
        img_size=img_size,
        mae_patch=mae_patch,
        mae_embed=mae_embed,
        mae_depth=mae_depth,
        mae_heads=mae_heads,
        dehaze_cfg=None
    ).to(device)

    model.eval()

    # ===== ÊäÈë³ß´ç£ºÂÛÎÄ±ØÐëÐ´Çå³þ =====
    dummy_input = torch.randn(1, 3, img_size, img_size).to(device)

    macs, params = profile(model, inputs=(dummy_input,), verbose=False)

    macs, params = clever_format([macs, params], "%.3f")

    print(f"Params: {params}")
    print(f"MACs:   {macs}")

if __name__ == "__main__":
    main()
