# config.py
import os

class CFG:
    # paths
    data_root = "/path/to/dataset"  # contains "hazy/" and "clear/"
    train_hazy = os.path.join(data_root, "train", "hazy")
    train_clear = os.path.join(data_root, "train", "clear")
    val_hazy = os.path.join(data_root, "val", "hazy")
    val_clear = os.path.join(data_root, "val", "clear")
    save_dir = "./checkpoints"

    # data / transforms
    img_size = 224
    batch_size = 8
    num_workers = 4

    # training
    epochs = 100
    lr = 2e-4
    weight_decay = 0.0
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"

    # checkpointing
    save_every = 5
    resume = None  # path/to/checkpoint.pth to resume or None

cfg = CFG()