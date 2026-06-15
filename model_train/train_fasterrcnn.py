# !/user/bin/env python3
# -*- coding: utf-8 -*-
from tqdm import tqdm
import os
import torch
import torchvision

from PIL import Image

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import torchvision.transforms as T

import xml.etree.ElementTree as ET

# ======================================
# 自动读取类别
# ======================================

annotation_dir = "../PlantDoc_Detection/train_split/annotations"

class_names = set()

for xml_file in os.listdir(annotation_dir):

    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(
        annotation_dir,
        xml_file
    )

    try:

        tree = ET.parse(xml_path)

        root = tree.getroot()

        for obj in root.findall("object"):

            name = obj.find("name").text

            class_names.add(name)

    except Exception as e:

        print(f"读取XML失败: {xml_file}")
        print(e)

# 排序
CLASSES = sorted(list(class_names))

print("类别列表：")
print(CLASSES)

print(f"类别数量: {len(CLASSES)}")

# ======================================
# dataset
# ======================================

class PlantDocDataset(Dataset):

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

        print(f"读取到图片数量: {len(self.images)}")

    def __len__(self):

        return len(self.images)

    def __getitem__(self, idx):

        image_name = self.images[idx]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        annotation_path = os.path.join(

            self.annotation_dir,

            image_name.replace(
                ".jpg",
                ".xml"
            )
        )

        # ==========================
        # 图片不存在
        # ==========================

        if not os.path.exists(image_path):

            print(f"图片不存在: {image_path}")

        # ==========================
        # xml不存在
        # ==========================

        if not os.path.exists(annotation_path):

            print(f"XML不存在: {annotation_path}")

        # ==========================
        # 读取图片
        # ==========================

        try:

            image = Image.open(
                image_path
            ).convert("RGB")

        except Exception as e:

            print(f"图片读取失败: {image_path}")
            print(e)

            raise e

        # ==========================
        # 读取 xml
        # ==========================

        try:

            tree = ET.parse(
                annotation_path
            )

            root = tree.getroot()

        except Exception as e:

            print(f"XML读取失败: {annotation_path}")
            print(e)

            raise e

        boxes = []

        labels = []

        # ==========================
        # 读取目标
        # ==========================

        for obj in root.findall("object"):

            try:

                label = obj.find("name").text

                bndbox = obj.find("bndbox")

                xmin = int(
                    float(
                        bndbox.find("xmin").text
                    )
                )

                ymin = int(
                    float(
                        bndbox.find("ymin").text
                    )
                )

                xmax = int(
                    float(
                        bndbox.find("xmax").text
                    )
                )

                ymax = int(
                    float(
                        bndbox.find("ymax").text
                    )
                )

                # 坐标非法
                if xmax <= xmin or ymax <= ymin:

                    print(f"非法框: {image_name}")

                    continue

                boxes.append([
                    xmin,
                    ymin,
                    xmax,
                    ymax
                ])

                # +1 背景类
                labels.append(
                    CLASSES.index(label) + 1
                )

            except Exception as e:

                print(f"解析object失败: {image_name}")
                print(e)

        # ==========================
        # 没有目标
        # ==========================

        if len(boxes) == 0:

            print(f"没有有效目标: {image_name}")

            # 给一个假框
            boxes = [[0, 0, 1, 1]]

            labels = [1]

        boxes = torch.as_tensor(
            boxes,
            dtype=torch.float32
        )

        labels = torch.as_tensor(
            labels,
            dtype=torch.int64
        )

        target = {

            "boxes": boxes,

            "labels": labels
        }

        if self.transforms:

            image = self.transforms(image)

        return image, target


# ======================================
# transform
# ======================================

transform = T.Compose([

    T.ToTensor()
])

# ======================================
# dataset
# ======================================

train_dataset = PlantDocDataset(

    image_dir=
    "../PlantDoc_Detection/train_split/images",

    annotation_dir=
    "../PlantDoc_Detection/train_split/annotations",

    transforms=transform
)

valid_dataset = PlantDocDataset(

    image_dir=
    "../PlantDoc_Detection/valid/images",

    annotation_dir=
    "../PlantDoc_Detection/valid/annotations",

    transforms=transform
)

# ======================================
# dataloader
# ======================================

def collate_fn(batch):

    return tuple(zip(*batch))

train_loader = DataLoader(

    train_dataset,

    batch_size=1,

    shuffle=True,

    collate_fn=collate_fn,

    num_workers=0
)

valid_loader = DataLoader(

    valid_dataset,

    batch_size=1,

    shuffle=False,

    collate_fn=collate_fn,

    num_workers=0
)

# ======================================
# model
# ======================================

from torchvision.models.detection import \
    FasterRCNN_ResNet50_FPN_Weights

print("开始加载模型...")

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(

    weights=
    FasterRCNN_ResNet50_FPN_Weights.DEFAULT
)

print("模型加载完成")

# +1 背景类
num_classes = len(CLASSES) + 1

# 获取输入特征
in_features = (
    model.roi_heads.box_predictor
    .cls_score
    .in_features
)

# 替换分类头
model.roi_heads.box_predictor = (
    torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features,
        num_classes
    )
)

# ======================================
# device
# ======================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)

print(f"使用设备: {device}")

model.to(device)

# ======================================
# optimizer
# ======================================

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=0.0001
)

# ======================================
# train
# ======================================

num_epochs = 3

best_loss = 999999

print("开始训练...")

for epoch in range(num_epochs):

    print(f"\n========== Epoch {epoch+1} ==========")

    model.train()

    total_loss = 0

    # tqdm进度条
    progress_bar = tqdm(

        train_loader,

        desc=f"Epoch {epoch+1}"
    )

    for batch_idx, (images, targets) in enumerate(progress_bar):

        images = [

            img.to(device)

            for img in images
        ]

        targets = [

            {

                k: v.to(device)

                for k, v in t.items()
            }

            for t in targets
        ]

        try:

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

            total_loss += losses.item()

            # 实时显示loss
            progress_bar.set_postfix(
                loss=losses.item()
            )

        except Exception as e:

            print("训练出错:")
            print(e)

            continue

    avg_loss = total_loss / len(train_loader)

    print(

        f"\nEpoch [{epoch+1}/{num_epochs}] "
        f"Average Loss: {avg_loss:.4f}"
    )

    # 保存最佳模型
    if avg_loss < best_loss:

        best_loss = avg_loss

        os.makedirs(
            "../weights",
            exist_ok=True
        )

        torch.save(

            model.state_dict(),

            "../models/best_detection_model_1.pth"
        )

        print("保存最优模型")

print("训练完成")