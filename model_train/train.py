import os
import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0

from torch.utils.data import DataLoader
from tqdm import tqdm

# =========================
# 1. 数据集路径
# =========================

DATASET_DIR = "../datasets"

# =========================
# 2. 训练参数
# =========================

BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001
IMAGE_SIZE = 224

# =========================
# 3. 数据预处理
# =========================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# =========================
# 4. 加载数据集
# =========================

train_dataset = datasets.ImageFolder(
    root=os.path.join(DATASET_DIR, "train"),
    transform=transform
)

val_dataset = datasets.ImageFolder(
    root=os.path.join(DATASET_DIR, "val"),
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =========================
# 5. 自动获取类别
# =========================

classes = train_dataset.classes

num_classes = len(classes)

print("类别：")
for i, cls in enumerate(classes):
    print(i, cls)

# 保存类别
with open("classes.txt", "w", encoding="utf-8") as f:
    for cls in classes:
        f.write(cls + "\n")

# =========================
# 6. 加载模型
# =========================

model = efficientnet_b0(pretrained=True)

# 修改最后分类层
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

# =========================
# 7. GPU
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("使用设备：", device)

model = model.to(device)

# =========================
# 8. 损失函数
# =========================

criterion = nn.CrossEntropyLoss()

# =========================
# 9. 优化器
# =========================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

# =========================
# 10. 开始训练
# =========================

best_acc = 0

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    loop = tqdm(train_loader)

    for images, labels in loop:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += predicted.eq(labels).sum().item()

        loop.set_description(
            f"Epoch [{epoch+1}/{EPOCHS}]"
        )

    train_acc = 100. * correct / total

    print(f"\nTrain Acc: {train_acc:.2f}%")

    # =====================
    # 验证
    # =====================

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

    val_acc = 100. * correct / total

    print(f"Val Acc: {val_acc:.2f}%")

    # =====================
    # 保存最好模型
    # =====================

    if val_acc > best_acc:

        best_acc = val_acc

        torch.save(
            model.state_dict(),
            "../models/best_classifier_model.pth"
        )

        print("模型已保存")

print("\n训练完成")
print("最佳准确率：", best_acc)