# !/user/bin/env python3
# -*- coding: utf-8 -*-
import os
import random
import shutil

# 原始 train 路径
train_dir = "../datasets/train"

# 新 val 路径
val_dir = "../datasets/val"

# 验证集比例
val_ratio = 0.2

# 遍历每个类别
classes = os.listdir(train_dir)

for cls in classes:

    cls_train_path = os.path.join(train_dir, cls)

    cls_val_path = os.path.join(val_dir, cls)

    # 创建 val 类别目录
    os.makedirs(cls_val_path, exist_ok=True)

    # 获取所有图片
    images = os.listdir(cls_train_path)

    # 打乱
    random.shuffle(images)

    # 取20%
    val_count = int(len(images) * val_ratio)

    val_images = images[:val_count]

    print(f"{cls}: {val_count} 张移到 val")

    # 移动图片
    for img in val_images:

        src = os.path.join(cls_train_path, img)

        dst = os.path.join(cls_val_path, img)

        shutil.move(src, dst)

print("val 数据集划分完成")