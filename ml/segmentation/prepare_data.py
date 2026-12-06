import json
import os
import zipfile

FOLDER = "data/fashionpedia"
OUT = FOLDER + "/images"

os.makedirs(OUT, exist_ok=True)

info = json.load(open(FOLDER + "/instances_attributes_val2020.json"))
names = [img["file_name"] for img in info["images"]]

with zipfile.ZipFile(FOLDER + "/val_test2020.zip") as z:
    for n in names:
        data = z.read("test/" + n)
        with open(OUT + "/" + n, "wb") as f:
            f.write(data)

print(len(os.listdir(OUT)), "images saved")