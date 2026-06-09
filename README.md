# Oxford Pet Classification

A PyTorch-based image classification project using **ResNet18 Transfer Learning**.

This project implements a complete deep learning workflow including:

- Dataset processing
- Data augmentation
- ResNet18 model training
- Transfer learning
- Fine-tuning
- Frozen backbone training
- Model evaluation
- Image inference
- FastAPI deployment


## Project Overview

This project uses the **Oxford-IIIT Pet Dataset** for multi-class image classification.

The model uses:

- Backbone: ResNet18
- Pretrained weights: ImageNet
- Framework: PyTorch
- Deployment: FastAPI


Two transfer learning strategies are implemented:

1. Fine-tuning pretrained ResNet18
2. Freezing pretrained backbone and training only classifier


---

## Project Structure

```
oxford-pet-classification

├── models/
│   └── resnet.py
│
├── dataset.py
├── train.py
├── evaluate.py
├── infer.py
├── api.py
│
├── config.py
├── utils.py
├── logger.py
│
├── templates/
│   └── index.html
│
├── assets/
│   ├── web_demo.png
│   ├── finetune_loss.png
│   ├── finetune_accuracy.png
│   ├── finetune_confusion_matrix.png
│   ├── freeze_loss.png
│   ├── freeze_accuracy.png
│   ├── freeze_confusion_matrix.png
│   └── comparison.png
│
└── requirements.txt
```


---

# Environment Setup

Install dependencies:

```bash
pip install -r requirements.txt
```


Main libraries:

- PyTorch
- Torchvision
- FastAPI
- Scikit-learn
- Matplotlib


---

# Dataset

Dataset:

**Oxford-IIIT Pet Dataset**

Features:

- 37 categories
- Cat and dog breeds
- Automatically downloaded by torchvision


---

# Model

## ResNet18 Transfer Learning

The project uses ImageNet pretrained ResNet18.

Configuration:

```python
use_pretrained=True
```


Two training modes are supported.


---

# Experiment 1: Fine-tuning


Configuration:

```python
use_pretrained=True
freeze_backbone=False
```


All ResNet18 parameters are updated during training.

The pretrained feature extractor adapts to the Oxford Pet dataset.


## Result


Accuracy:

```
0.8855
```


Loss Curve:


<img src="assets/finetune_loss.png" width="650">


Accuracy Curve:


<img src="assets/finetune_accuracy.png" width="650">


Confusion Matrix:


<img src="assets/finetune_confusion_matrix.png" width="650">



---

# Experiment 2: Frozen Backbone


Configuration:

```python
use_pretrained=True
freeze_backbone=True
```


The ResNet18 backbone parameters are frozen.

Only the final classifier layer is trained.


## Result


Accuracy:

```
0.8297
```


Loss Curve:


<img src="assets/freeze_loss.png" width="650">


Accuracy Curve:


<img src="assets/freeze_accuracy.png" width="650">


Confusion Matrix:


<img src="assets/freeze_confusion_matrix.png" width="650">



---

# Experiment Comparison


<img src="assets/comparison.png" width="700">


## Conclusion

Fine-tuning achieves better performance because the pretrained feature extractor can adapt to the target dataset.

Frozen backbone training reduces training cost and trainable parameters, but the final accuracy is lower.


---

# Training


Run:

```bash
python train.py
```


The training pipeline includes:

- Data loading
- Data augmentation
- Forward propagation
- Back propagation
- Validation
- Early stopping
- Learning rate scheduling
- Best checkpoint saving



---

# Inference


After training:

```bash
python infer.py
```


The inference module provides:

- Top-3 predictions
- Confidence scores
- Inference time


Example:

```json
{
    "class": "Persian",
    "confidence": 0.92
}
```


---

# Web Deployment


Start FastAPI server:


```bash
uvicorn api:app --reload
```


Open browser:


```
http://127.0.0.1:8000
```


Web Demo:


<img src="assets/web_demo.png" width="700">



---

# Features Implemented


- Complete PyTorch training pipeline
- ResNet18 transfer learning
- Fine-tuning experiment
- Frozen backbone experiment
- TensorBoard logging
- Model checkpoint saving
- Loss visualization
- Accuracy visualization
- Confusion matrix evaluation
- Classification report
- FastAPI deployment
- Web image classification


---

# Future Improvements


Possible improvements:

- Add more CNN architectures
- Add mixed precision training
- Add learning rate warmup
- Docker deployment
- Cloud deployment
- Model API optimization


---
## Author

白荣林

AI / Deep Learning Project