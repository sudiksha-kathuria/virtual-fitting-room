import json
import numpy as np
from pycocotools import mask as mask_utils
import random
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split

ROOT = "/kaggle/input/datasets/sudikshakathuria/fashionpedia-val"
IMG_DIR = ROOT + "/images/images"
WHOLE_ITEMS = 27

def load_annotations():
    info = json.load(open(ROOT + "/instances_attributes_val2020.json"))
    by_image = {}
    for a in info["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    return info["images"], by_image

def one_mask(seg, h, w):
    if isinstance(seg, list):
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    else:
        rle = seg
    return mask_utils.decode(rle)

def garment_mask(img_info, by_image):
    h, w = img_info["height"], img_info["width"]
    mask = np.zeros((h, w), dtype=np.uint8)
    for a in by_image.get(img_info["id"], []):
        if a["category_id"] < WHOLE_ITEMS:
            mask = np.maximum(mask, one_mask(a["segmentation"], h, w))
    return mask

SIZE = 256
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

class GarmentDataset(Dataset):
    def __init__(self, images, by_image, train):
        self.images = images
        self.by_image = by_image
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        info = self.images[i]
        photo = Image.open(IMG_DIR + "/" + info["file_name"]).convert("RGB")
        mask = Image.fromarray(garment_mask(info, self.by_image) * 255)

        photo = TF.resize(photo, [SIZE, SIZE])
        mask = TF.resize(mask, [SIZE, SIZE], interpolation=TF.InterpolationMode.NEAREST)

        if self.train and random.random() < 0.5:
            photo = TF.hflip(photo)
            mask = TF.hflip(mask)

        photo = TF.normalize(TF.to_tensor(photo), MEAN, STD)
        mask = (TF.to_tensor(mask) > 0.5).float()
        return photo, mask

def make_loaders(batch_size=16):
    images, by_image = load_annotations()
    train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)

    train_loader = DataLoader(GarmentDataset(train_imgs, by_image, train=True),
                              batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(GarmentDataset(val_imgs, by_image, train=False),
                            batch_size=batch_size, num_workers=2)
    return train_loader, val_loader