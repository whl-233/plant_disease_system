import os
import random
import shutil

# ==========================
# 原始 train 路径
# ==========================

source_dir = "../PlantDoc_Detection/train"

# ==========================
# 输出路径
# ==========================

train_img_dir = "../PlantDoc_Detection/train_split/images"
train_ann_dir = "../PlantDoc_Detection/train_split/annotations"

valid_img_dir = "../PlantDoc_Detection/valid/images"
valid_ann_dir = "../PlantDoc_Detection/valid/annotations"

# 创建文件夹
os.makedirs(train_img_dir, exist_ok=True)
os.makedirs(train_ann_dir, exist_ok=True)

os.makedirs(valid_img_dir, exist_ok=True)
os.makedirs(valid_ann_dir, exist_ok=True)

# ==========================
# 获取所有 jpg
# ==========================

images = [

    f for f in os.listdir(source_dir)

    if f.endswith(".jpg")
]

# 打乱
random.shuffle(images)

# 8:2划分
split_index = int(len(images) * 0.8)

train_images = images[:split_index]

valid_images = images[split_index:]

# ==========================
# 训练集
# ==========================

for img_name in train_images:

    xml_name = img_name.replace(
        ".jpg",
        ".xml"
    )

    xml_path = os.path.join(
        source_dir,
        xml_name
    )

    # 没有xml
    if not os.path.exists(xml_path):

        print(f"缺少标注: {xml_name}")

        continue

    shutil.copy(

        os.path.join(
            source_dir,
            img_name
        ),

        os.path.join(
            train_img_dir,
            img_name
        )
    )

    shutil.copy(

        xml_path,

        os.path.join(
            train_ann_dir,
            xml_name
        )
    )

# ==========================
# 验证集
# ==========================

for img_name in valid_images:

    xml_name = img_name.replace(
        ".jpg",
        ".xml"
    )

    xml_path = os.path.join(
        source_dir,
        xml_name
    )

    if not os.path.exists(xml_path):

        print(f"缺少标注: {xml_name}")

        continue

    shutil.copy(

        os.path.join(
            source_dir,
            img_name
        ),

        os.path.join(
            valid_img_dir,
            img_name
        )
    )

    shutil.copy(

        xml_path,

        os.path.join(
            valid_ann_dir,
            xml_name
        )
    )

print("数据集划分完成")