# datasets.py
import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class PairedDehazeDataset(Dataset):
    """
    Assumes directory structure:
      root/hazy/<name>.png
      root/clear/<name>.png
    and hazy/ and clear/ have identical file lists.
    """
    def __init__(self, hazy_dir, clear_dir, img_size=224, augment=False):
        self.hazy_dir = hazy_dir
        self.clear_dir = clear_dir
        self.names = sorted(os.listdir(hazy_dir))
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
        self.augment = augment
        if augment:
            self.aug = T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip()
            ])
        else:
            self.aug = None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        hazy = Image.open(os.path.join(self.hazy_dir, name)).convert("RGB")
        clear = Image.open(os.path.join(self.clear_dir, name)).convert("RGB")
        # optional augmentation (applied before resize to keep geometry)
        if self.aug:
            seed = None
            # PIL transforms in torchvision randomize internally; to keep same aug, we use functional if needed.
            # keep simple: only horizontal flip controlled by random
            import random
            if random.random() > 0.5:
                hazy = hazy.transpose(Image.FLIP_LEFT_RIGHT)
                clear = clear.transpose(Image.FLIP_LEFT_RIGHT)
        hazy = self.transform(hazy)
        clear = self.transform(clear)
        return hazy, clear, name