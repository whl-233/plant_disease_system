# !/user/bin/env python3
# -*- coding: utf-8 -*-
# -*- coding:utf-8 -*-

import os
import math

import torch
import torch.nn as nn

from PIL import Image

import matplotlib.pyplot as plt

from torchvision import transforms
from torchvision.models import efficientnet_b0


# ====================================
# 类别
# ====================================

def load_classes():

    classes = []

    with open(
            "model_train/classes.txt",
            "r",
            encoding="utf-8"
    ) as f:

        for line in f:

            classes.append(line.strip())

    return classes


# ====================================
# 模型
# ====================================

def load_model():

    classes = load_classes()

    model = efficientnet_b0(pretrained=False)

    model.classifier[1] = nn.Linear(

        model.classifier[1].in_features,

        len(classes)
    )

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )

    model.load_state_dict(

        torch.load(

            "models/best_classifier_model.pth",

            map_location=device
        )
    )

    model.to(device)

    model.eval()

    return model, classes, device


# ====================================
# 网格图
# ====================================

def generate_grid(
        image_root,
        save_path,
        max_per_class=10
):

    print("========== 开始生成网格图 ==========")

    print("数据集路径：", os.path.abspath(image_root))

    model, classes, device = load_model()

    transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor()
    ])

    records = []

    # ==========================
    # 遍历类别
    # ==========================

    for gt_class in os.listdir(image_root):

        class_dir = os.path.join(
            image_root,
            gt_class
        )

        if not os.path.isdir(class_dir):
            continue

        print(f"\n当前类别: {gt_class}")

        image_list = os.listdir(class_dir)

        print(
            f"图片数量: {len(image_list)}"
        )

        # 测试阶段只取前10张
        image_list = image_list[:max_per_class]

        for img_name in image_list:

            img_path = os.path.join(
                class_dir,
                img_name
            )

            try:

                image = Image.open(
                    img_path
                ).convert("RGB")

                tensor = transform(
                    image
                ).unsqueeze(0).to(device)

                with torch.no_grad():

                    output = model(tensor)

                    prob = torch.softmax(
                        output,
                        dim=1
                    )

                    conf, pred = torch.max(
                        prob,
                        1
                    )

                pred_name = classes[
                    pred.item()
                ]

                records.append({

                    "img": image,

                    "gt": gt_class,

                    "pred": pred_name,

                    "conf": conf.item()
                })

                print(
                    f"成功: {img_name}"
                )

            except Exception as e:

                print(
                    f"失败: {img_path}"
                )

                print(e)

    # ==========================
    # 检查结果
    # ==========================

    print("\n========== 统计 ==========")

    print(
        "总记录数:",
        len(records)
    )

    if len(records) == 0:

        print(
            "没有读取到任何图片"
        )

        return

    correct = [

        r for r in records

        if r["gt"] == r["pred"]
    ]

    wrong = [

        r for r in records

        if r["gt"] != r["pred"]
    ]

    print(
        "正确数量:",
        len(correct)
    )

    print(
        "错误数量:",
        len(wrong)
    )

    samples = correct[:12] + wrong[:13]

    if len(samples) == 0:

        print(
            "samples为空"
        )

        return

    # ==========================
    # 绘图
    # ==========================

    cols = 5

    rows = math.ceil(
        len(samples) / cols
    )

    plt.figure(
        figsize=(20, 15)
    )

    for i, item in enumerate(samples):

        plt.subplot(
            rows,
            cols,
            i + 1
        )

        plt.imshow(item["img"])

        plt.axis("off")

        title_color = (

            "green"

            if item["gt"] == item["pred"]

            else "red"
        )

        plt.title(

            f"GT:{item['gt']}\n"
            f"Pred:{item['pred']}\n"
            f"Conf:{item['conf']:.2f}",

            fontsize=8,

            color=title_color
        )

    plt.tight_layout()

    # ==========================
    # 创建目录
    # ==========================

    os.makedirs(

        os.path.dirname(
            save_path
        ),

        exist_ok=True
    )

    plt.savefig(

        save_path,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()

    print(
        "\n保存成功：",
        os.path.abspath(save_path)
    )

    print(
        "========== 结束 =========="
    )