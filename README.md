# Plant Disease Intelligent Diagnosis System

## Project Introduction

Plant Disease Intelligent Diagnosis System is a deep learning based web application for plant leaf disease identification and lesion detection.

The system integrates image classification, object detection and model visualization technologies to help users quickly identify crop diseases through leaf images. Users can upload plant leaf images through a web interface, and the system automatically performs disease classification, lesion localization and result visualization.

This project is developed using Flask and PyTorch, and deploys trained deep learning models for real-time prediction and analysis.

---

## Features

### Disease Classification

* Upload plant leaf images
* Automatic disease category prediction
* Confidence score display
* EfficientNet-B0 classification model

### Disease Detection

* Automatic lesion localization
* Bounding box visualization
* Disease category labeling
* Faster R-CNN detection model

### Classification Result Visualization

* Original Image
* Ground Truth Label
* Predicted Label
* Confidence Score
* Correct and Incorrect Sample Grid

### Grad-CAM Heatmap Visualization

* Original Image
* Heatmap
* Overlay Visualization
* Disease Region Attention Analysis

### Web Interface

* Image Upload
* Model Selection
* Online Prediction
* Result Visualization

---

## System Architecture

```text
User Upload Image
        │
        ▼
Flask Web Application
        │
 ┌──────┴──────┐
 ▼             ▼
Classification Detection
(EfficientNet) (FasterRCNN)
 │             │
 ▼             ▼
Disease      Lesion Box
Prediction   Localization
 │             │
 └──────┬──────┘
        ▼
 Visualization
        ▼
 Result Display
```

---

## Dataset

This project uses the PlantDoc dataset.

Dataset structure:

```text
PlantDoc_Detection
├── train_split
│   ├── images
│   └── annotations
├── valid
│   ├── images
│   └── annotations
```

Annotation format:

```text
Pascal VOC XML
```

---

## Deep Learning Models

### Classification Model

Model: EfficientNet-B0

Advantages:

* Lightweight architecture
* High classification accuracy
* Efficient parameter utilization
* Suitable for agricultural image classification

### Detection Model

Model: Faster R-CNN ResNet50 FPN

Advantages:

* Accurate object localization
* Multi-scale feature extraction
* Robust disease lesion detection

---

## Project Structure

```text
plant_disease_system/
│
├── app.py
├── requirements.txt
│
├── models/
│   ├── best_classifier_model.pth
│   └── best_detection_model.pth
│
├── templates/
│   └── index.html
│
├── static/
│   ├── uploads/
│   ├── results/
│   ├── css/
│   └── js/
│
├── model_train/
│   ├── train_classifier.py
│   ├── train_fastercnn.py
│   └── classes.txt
│
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/yourname/plant-disease-system.git

cd plant-disease-system
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Project

```bash
python app.py
```

Open browser:

```text
http://127.0.0.1:5000
```

---

## Visualization Results

### Disease Classification

* Predicted Category
* Confidence Score
* Classification Grid

### Disease Detection

* Bounding Box
* Disease Label
* Confidence Score

### Grad-CAM

* Heatmap
* Attention Region Visualization

---

## Technologies Used

* Python
* Flask
* PyTorch
* Torchvision
* OpenCV
* NumPy
* Pillow
* HTML
* CSS
* JavaScript

---

## Future Improvements

* YOLOv8 disease detection
* Disease segmentation
* Mobile deployment
* Multi-crop support
* Model optimization and acceleration

---

## License

This project is for academic research and educational purposes only.
