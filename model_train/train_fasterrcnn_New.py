# !/user/bin/env python3
# -*- coding: utf-8 -*-

from tqdm import tqdm

import os
import torch
import torchvision
import xml.etree.ElementTree as ET

from PIL import Image

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import torchvision.transforms as T

# ==================================================
# 自动读取类别
# ==================================================

annotation_dir = "../PlantDoc_Detection/train_split/annotations"  # 标注文件所在目录

class_names = set()

for xml_file in os.listdir(annotation_dir):       # 遍历标注目录中的所有文件

    if not xml_file.endswith(".xml"):           # 如果不是xml文件
        continue

    xml_path = os.path.join(
        annotation_dir,
        xml_file
    )

    tree = ET.parse(xml_path)

    root = tree.getroot()

    for obj in root.findall("object"):

        name = obj.find("name").text

        class_names.add(name)

CLASSES = sorted(list(class_names))

print("类别:")
print(CLASSES)

NUM_CLASSES = len(CLASSES) + 1

# ==================================================
# 数据增强
# ==================================================

train_transform = T.Compose([

    T.RandomHorizontalFlip(0.5),

    T.RandomVerticalFlip(0.2),

    T.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    T.ToTensor()
])

val_transform = T.Compose([
    T.ToTensor()
])

# ==================================================
# Dataset
# ==================================================

class PlantDocDataset(Dataset):           # 自定义数据集类

    def __init__(
            self,
            image_dir,
            annotation_dir,
            transforms=None
    ):

        self.image_dir = image_dir

        self.annotation_dir = annotation_dir

        self.transforms = transforms

        self.images = [

            f for f in os.listdir(image_dir)

            if f.endswith(".jpg")
        ]

        print(
            f"{image_dir} 图片数:",
            len(self.images)
        )

    def __len__(self):

        return len(self.images)

    def __getitem__(self, idx):

        image_name = self.images[idx]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        xml_path = os.path.join(
            self.annotation_dir,
            image_name.replace(".jpg", ".xml")
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        tree = ET.parse(xml_path)

        root = tree.getroot()

        boxes = []

        labels = []

        for obj in root.findall("object"):

            label = obj.find("name").text

            bbox = obj.find("bndbox")

            xmin = int(float(bbox.find("xmin").text))
            ymin = int(float(bbox.find("ymin").text))
            xmax = int(float(bbox.find("xmax").text))
            ymax = int(float(bbox.find("ymax").text))

            if xmax <= xmin:
                continue

            if ymax <= ymin:
                continue

            boxes.append([
                xmin,
                ymin,
                xmax,
                ymax
            ])

            labels.append(
                CLASSES.index(label) + 1
            )

        if len(boxes) == 0:

            boxes = [[0, 0, 1, 1]]

            labels = [1]

        target = {

            "boxes": torch.as_tensor(
                boxes,
                dtype=torch.float32
            ),

            "labels": torch.as_tensor(
                labels,
                dtype=torch.int64
            )
        }

        if self.transforms:
            image = self.transforms(image)

        return image, target

# ==================================================
# Dataset
# ==================================================

train_dataset = PlantDocDataset(

    image_dir=
    "../PlantDoc_Detection/train_split/images",

    annotation_dir=
    "../PlantDoc_Detection/train_split/annotations",

    transforms=train_transform
)

valid_dataset = PlantDocDataset(

    image_dir=
    "../PlantDoc_Detection/valid/images",

    annotation_dir=
    "../PlantDoc_Detection/valid/annotations",

    transforms=val_transform
)

# ==================================================
# Dataloader
# ==================================================

def collate_fn(batch):

    return tuple(zip(*batch))

train_loader = DataLoader(

    train_dataset,

    batch_size=4,

    shuffle=True,

    collate_fn=collate_fn,

    num_workers=0
)

valid_loader = DataLoader(

    valid_dataset,

    batch_size=4,

    shuffle=False,

    collate_fn=collate_fn,

    num_workers=0
)

# ==================================================
# Model
# ==================================================
# 导入官方预训练权重
from torchvision.models.detection import \
    FasterRCNN_ResNet50_FPN_Weights
# 加载FasterRCNN模型
# 使用COCO数据集预训练参数
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(

    weights=
    FasterRCNN_ResNet50_FPN_Weights.DEFAULT
)

in_features = (
    model.roi_heads.box_predictor
    .cls_score.in_features
)

model.roi_heads.box_predictor = (

    torchvision.models.detection
    .faster_rcnn
    .FastRCNNPredictor(

        in_features,

        NUM_CLASSES
    )
)

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)

model.to(device)

print("使用设备:", device)

# ==================================================
# Optimizer
# ==================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=1e-4,

    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=3
)

# ==================================================
# Train
# ==================================================

num_epochs = 20

best_val_loss = 999999

early_stop_count = 0

for epoch in range(num_epochs):

    print(
        f"\n========== Epoch {epoch+1} =========="
    )

    # --------------------------------
    # Train
    # --------------------------------

    model.train()

    train_loss = 0

    pbar = tqdm(train_loader)

    for images, targets in pbar:

        images = [

            img.to(device)

            for img in images
        ]

        targets = [

            {
                k:v.to(device)

                for k,v in t.items()
            }

            for t in targets
        ]

        loss_dict = model(
            images,
            targets
        )

        losses = sum(
            loss
            for loss in loss_dict.values()
        )

        optimizer.zero_grad()

        losses.backward()

        optimizer.step()

        train_loss += losses.item()

        pbar.set_postfix(
            loss=losses.item()
        )

    train_loss /= len(train_loader)

    print(
        "Train Loss:",
        round(train_loss,4)
    )

    # --------------------------------
    # Validation
    # --------------------------------

    model.train()

    val_loss = 0

    with torch.no_grad():

        for images, targets in valid_loader:

            images = [
                img.to(device)
                for img in images
            ]

            targets = [
                {
                    k:v.to(device)
                    for k,v in t.items()
                }
                for t in targets
            ]

            loss_dict = model(
                images,
                targets
            )

            losses = sum(
                loss
                for loss in loss_dict.values()
            )

            val_loss += losses.item()

    val_loss /= len(valid_loader)

    print(
        "Val Loss:",
        round(val_loss,4)
    )

    scheduler.step(val_loss)

    # --------------------------------
    # Save Best
    # --------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        early_stop_count = 0

        os.makedirs(
            "../models",
            exist_ok=True
        )

        torch.save(

            model.state_dict(),

            "../models/best_detection_model.pth"
        )

        print("保存最佳模型")

    else:

        early_stop_count += 1

        print(
            "EarlyStop:",
            early_stop_count
        )

    if early_stop_count >= 5:

        print("提前停止训练")

        break

print("训练结束")