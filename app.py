from flask import Flask
from flask import render_template
from flask import request
from flask import jsonify

import os
import cv2
import torch
import torchvision

from PIL import Image

import torchvision.transforms as T

# ======================================
# Flask
# ======================================

app = Flask(__name__)

# ======================================
# 路径
# ======================================

UPLOAD_FOLDER = "static/uploads"

RESULT_FOLDER = "static/results"

MODEL_FOLDER = "models"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

os.makedirs(
    RESULT_FOLDER,
    exist_ok=True
)

# ======================================
# 自动读取模型
# ======================================

all_models = os.listdir(MODEL_FOLDER)

classification_models = []

detection_models = []

for model_name in all_models:

    # 分类模型
    if "classifier" in model_name:

        classification_models.append(model_name)

    # 检测模型
    if "detection" in model_name:

        detection_models.append(model_name)

print("分类模型:")
print(classification_models)

print("检测模型:")
print(detection_models)

# ======================================
# 首页
# ======================================

@app.route("/")
def index():

    return render_template(

        "index.html",

        cls_models=classification_models,

        det_models=detection_models
    )

# ======================================
# 分类接口
# ======================================

# =========================
# 分类检测接口
# =========================

@app.route("/classify", methods=["POST"])
def classify():

    import os
    import torch
    import torch.nn as nn

    from PIL import Image

    from torchvision import transforms
    from torchvision.models import efficientnet_b0

    # =========================
    # 检查文件
    # =========================

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "msg": "没有上传图片"
        })

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "msg": "图片为空"
        })

    # =========================
    # 保存图片
    # =========================

    upload_dir = "static/uploads"

    os.makedirs(upload_dir, exist_ok=True)

    image_path = os.path.join(
        upload_dir,
        file.filename
    )

    file.save(image_path)

    # =========================
    # 加载类别
    # =========================

    classes = []

    with open(
            "model_train/classes.txt",
            "r",
            encoding="utf-8"
    ) as f:

        for line in f:
            classes.append(line.strip())

    num_classes = len(classes)

    # =========================
    # 设备
    # =========================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # =========================
    # 创建模型
    # =========================

    model = efficientnet_b0(pretrained=False)

    # 修改分类层
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    # =========================
    # 加载训练好的权重
    # =========================

    model_path = "models/best_classifier_model.pth"

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device
        )
    )

    model = model.to(device)

    model.eval()

    # =========================
    # 图片预处理
    # =========================

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    # =========================
    # 开始预测
    # =========================

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )

    class_name = classes[predicted.item()]

    confidence = round(
        confidence.item() * 100,
        2
    )

    # =========================
    # 返回结果
    # =========================

    return jsonify({
        "success": True,
        "class": class_name,
        "confidence": confidence,
        "image_url": "/" + image_path.replace("\\", "/")
    })
# ======================================
# 检测接口
# ======================================
@app.route("/detect", methods=["POST"])
def detect():

    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn
    )

    from torchvision.models.detection.faster_rcnn import (
        FastRCNNPredictor
    )

    print("进入检测接口")

    file = request.files["image"]

    model_name = request.form["model"]

    save_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(save_path)

    print("图片保存成功")

    print("模型:")
    print(model_name)

    # ==========================
    # 类别
    # ==========================

    CLASSES = [
        'Apple Scab Leaf',
        'Apple leaf',
        'Apple rust leaf',
        'Bell_pepper leaf',
        'Bell_pepper leaf spot',
        'Blueberry leaf',
        'Cherry leaf',
        'Corn Gray leaf spot',
        'Corn leaf blight',
        'Corn rust leaf',
        'Peach leaf',
        'Potato leaf',
        'Potato leaf early blight',
        'Potato leaf late blight',
        'Raspberry leaf',
        'Soyabean leaf',
        'Squash Powdery mildew leaf',
        'Strawberry leaf',
        'Tomato Early blight leaf',
        'Tomato Septoria leaf spot',
        'Tomato leaf',
        'Tomato leaf bacterial spot',
        'Tomato leaf late blight',
        'Tomato leaf mosaic virus',
        'Tomato leaf yellow virus',
        'Tomato mold leaf',
        'Tomato two spotted spider mites leaf',
        'grape leaf',
        'grape leaf black rot'
    ]

    num_classes = len(CLASSES) + 1

    # ==========================
    # device
    # ==========================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ==========================
    # 创建模型
    # ==========================

    model = fasterrcnn_resnet50_fpn(
        weights=None
    )

    in_features = (
        model.roi_heads.box_predictor
        .cls_score
        .in_features
    )

    model.roi_heads.box_predictor = (
        FastRCNNPredictor(
            in_features,
            num_classes
        )
    )

    # ==========================
    # 加载权重
    # ==========================

    model_path = os.path.join(
        MODEL_FOLDER,
        model_name
    )

    print("加载模型:")
    print(model_path)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device
        )
    )

    model.to(device)

    model.eval()

    # ==========================
    # 图片预处理
    # ==========================

    image_pil = Image.open(
        save_path
    ).convert("RGB")

    transform = T.Compose([
        T.ToTensor()
    ])

    image_tensor = transform(
        image_pil
    )

    image_tensor = image_tensor.to(device)

    # ==========================
    # 推理
    # ==========================

    with torch.no_grad():

        outputs = model(
            [image_tensor]
        )

    outputs = outputs[0]

    # ==========================
    # 读取原图
    # ==========================

    image = cv2.imread(save_path)

    boxes = outputs["boxes"].cpu().numpy()

    labels = outputs["labels"].cpu().numpy()

    scores = outputs["scores"].cpu().numpy()

    print("检测目标数量:", len(boxes))

    # ==========================
    # 画框
    # ==========================

    for box, label, score in zip(
        boxes,
        labels,
        scores
    ):

        if score < 0.20:
            continue

        xmin, ymin, xmax, ymax = map(
            int,
            box
        )

        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 0, 255),
            3
        )

        class_name = CLASSES[
            label - 1
        ]

        cv2.putText(
            image,
            f"{class_name} {score:.2f}",
            (xmin, max(20, ymin - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    # ==========================
    # 保存结果
    # ==========================

    result_path = os.path.join(
        RESULT_FOLDER,
        "result.jpg"
    )

    cv2.imwrite(
        result_path,
        image
    )

    return jsonify({

        "image_url":
        "/static/results/result.jpg"
    })

@app.route(
    "/generate_grid",
    methods=["POST"]
)
def generate_grid_api():

    print(
        "\n进入 generate_grid 接口"
    )

    from utils.classification_grid import (
        generate_grid
    )

    save_path = (
        "static/results/class_grid.jpg"
    )

    generate_grid(

        image_root="datasets/test",

        save_path=save_path
    )

    print(
        "generate_grid执行完成"
    )

    return jsonify({

        "image_url":
        "/static/results/class_grid.jpg"
    })

@app.route(
    "/generate_cam",
    methods=["POST"]
)
def generate_cam_api():

    from utils.gradcam_visualize import (
        generate_gradcam
    )

    file = request.files["image"]

    upload_path = os.path.join(

        "static/uploads",

        file.filename
    )

    file.save(upload_path)

    save_dir = (
        "static/results/gradcam"
    )

    generate_gradcam(

        upload_path,

        save_dir
    )

    return jsonify({

        "original":
        "/static/results/gradcam/original.jpg",

        "heatmap":
        "/static/results/gradcam/heatmap.jpg",

        "overlay":
        "/static/results/gradcam/overlay.jpg"
    })

# ======================================
# main
# ======================================

if __name__ == "__main__":

    app.run(
        debug=True
    )