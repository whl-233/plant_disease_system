# !/user/bin/env python3
# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0

# ==========================
# 数据集路径
# ==========================

VAL_DIR = "../datasets/val"

# ==========================
# 类别
# ==========================

classes = sorted(os.listdir(VAL_DIR))

# ==========================
# 模型
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(
        "../models/best_classifier_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

# ==========================
# transform
# ==========================

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ==========================
# 统计
# ==========================

count_dict = {}

for cls in classes:
    count_dict[cls] = 0

for gt_class in classes:

    folder = os.path.join(
        VAL_DIR,
        gt_class
    )

    for img_name in os.listdir(folder):

        img_path = os.path.join(
            folder,
            img_name
        )

        image = Image.open(
            img_path
        ).convert("RGB")

        image = transform(image)

        image = image.unsqueeze(0)

        image = image.to(device)

        with torch.no_grad():

            output = model(image)

            pred = output.argmax(1).item()

        pred_class = classes[pred]

        count_dict[pred_class] += 1

# ==========================
# 画图
# ==========================

plt.figure(figsize=(8,5))

plt.bar(
    count_dict.keys(),
    count_dict.values()
)

plt.title("Disease Distribution")

plt.xlabel("Disease")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig(
    "class_distribution.png",
    dpi=300
)

plt.show()




plt.figure(figsize=(8,8))

plt.pie(
    count_dict.values(),
    labels=count_dict.keys(),
    autopct="%1.1f%%"
)

plt.title("Disease Ratio")

plt.savefig(
    "class_ratio_pie.png",
    dpi=300
)

plt.show()