import json
import numpy as np
from pycocotools import mask as mask_utils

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