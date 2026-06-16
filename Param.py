import torch
from thop import profile, clever_format

from models import MAE_DehazeFormer


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # -----------------------------
    # 1. ¹¹½¨Ä£ÐÍ£¨±ØÐëºÍÂÛÎÄÒ»ÖÂ£©
    # -----------------------------
    model = MAE_DehazeFormer(
        img_size=256,
        mae_patch=8,
        mae_embed=384,
        mae_depth=12,
        mae_heads=6
    ).to(device)

    model.eval()

    # -----------------------------
    # 2. ¹¹Ôì dummy input
    # -----------------------------
    dummy_input = torch.randn(1, 3, 256, 256).to(device)

    # -----------------------------
    # 3. ¼ÆËã MACs ºÍ Params
    # -----------------------------
    macs, params = profile(
        model,
        inputs=(dummy_input,),
        verbose=False
    )

    # -----------------------------
    # 4. ¸ñÊ½»¯Êä³ö
    # -----------------------------
    macs_str, params_str = clever_format(
        [macs, params], "%.3f"
    )

    print("=" * 60)
    print("Model Complexity Analysis")
    print("=" * 60)
    print(f"Input size : 3 ¡Á 256 ¡Á 256")
    print(f"Params     : {params_str}")
    print(f"MACs       : {macs_str}")
    print(f"FLOPs      : {float(macs) * 2 / 1e9:.3f} G")
    print("=" * 60)


if __name__ == "__main__":
    main()