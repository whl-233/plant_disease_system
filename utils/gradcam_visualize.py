# !/user/bin/env python3
# -*- coding: utf-8 -*-
# -*- coding:utf-8 -*-

import os

import cv2
import torch
import torch.nn as nn
import numpy as np

from PIL import Image

from torchvision.models import efficientnet_b0
from torchvision import transforms

from pytorch_grad_cam import GradCAM

from pytorch_grad_cam.utils.image import (
    show_cam_on_image
)


# ====================================
# 类别
# ====================================

def load_classes():

    classes=[]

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

    return model, device


# ====================================
# GradCAM
# ====================================

def generate_gradcam(
        image_path,
        save_dir
):

    os.makedirs(save_dir, exist_ok=True)

    model, device = load_model()

    # =========================
    # 读取原图
    # =========================
    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        (224, 224)
    )

    image_np = np.array(image)

    rgb = image_np.astype(
        np.float32
    ) / 255

    # =========================
    # 预处理输入模型
    # =========================
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    input_tensor = transform(image).unsqueeze(0).to(device)

    # =========================
    # Grad-CAM
    # =========================
    target_layers = [model.features[-1]]

    cam = GradCAM(model=model, target_layers=target_layers)

    grayscale_cam = cam(input_tensor=input_tensor)[0]  # HxW

    # =========================
    # heatmap
    # =========================
    heatmap = np.uint8(255 * grayscale_cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # =========================
    # resize heatmap到原图大小
    # =========================
    heatmap_resized = cv2.resize(
        heatmap,
        (rgb.shape[1], rgb.shape[0])
    )

    # overlay
    overlay = show_cam_on_image(
        rgb,
        grayscale_cam,
        use_rgb=True
    )

    # =========================
    # 保存图片
    # =========================
    cv2.imwrite(
        os.path.join(save_dir, "heatmap.jpg"),
        heatmap_resized
    )

    cv2.imwrite(
        os.path.join(save_dir, "overlay.jpg"),
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    )

    image.save(
        os.path.join(save_dir, "original.jpg")
    )

    print("GradCAM完成")