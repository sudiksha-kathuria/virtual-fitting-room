import os
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from classifier.classes import CLASS_MAP, CLASSES

DATA_FOLDER = "/kaggle/input/datasets/paramaggarwal/fashion-product-images-small"
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    normalize,
])
eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    normalize,
])


class ClothesDataset(Dataset):
    def __init__(self, table, transform):
        self.paths = table["path"].tolist()
        self.labels = [CLASS_TO_IDX[l] for l in table["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = ImageOps.exif_transpose(Image.open(self.paths[i])).convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image).convert("RGB")
        return self.transform(image), self.labels[i]


def make_splits(folder=DATA_FOLDER):
    df = pd.read_csv(folder + "/styles.csv", on_bad_lines="skip")

    article_to_class = {a: c for c, items in CLASS_MAP.items() for a in items}
    df["label"] = df["articleType"].map(article_to_class)
    df = df.dropna(subset=["label"])
    df = df.sample(frac=1, random_state=42).groupby("label").head(2000)

    df["path"] = folder + "/images/" + df["id"].astype(str) + ".jpg"
    df = df[df["path"].apply(os.path.exists)]

    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42)
    return train_df, val_df, test_df


def make_loaders(batch_size=32):
    train_df, val_df, test_df = make_splits()
    train_loader = DataLoader(ClothesDataset(train_df, train_tf),
                              batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(ClothesDataset(val_df, eval_tf),
                            batch_size=batch_size, num_workers=2)
    test_loader = DataLoader(ClothesDataset(test_df, eval_tf),
                             batch_size=batch_size, num_workers=2)
    return train_loader, val_loader, test_loader