# Oxford-IIIT Pet Image Classification

基于 PyTorch 的 Oxford-IIIT Pet 图像分类项目。

本项目使用 ResNet18 迁移学习完成 37 类猫狗品种分类，并实现完整深度学习工程流程：

- 数据加载与增强
- 模型训练
- 迁移学习
- 模型评估
- 单张图片推理
- FastAPI Web 部署


## Project Structure

```
oxford-pet-classification
│
├── models
│   ├── cnn.py
│   └── resnet.py
│
├── templates
│   └── index.html
│
├── assets
│   ├── demo
│   ├── finetune
│   ├── freeze
│   └── comparison.png
│
├── train.py
├── infer.py
├── api.py
├── dataset.py
├── evaluate.py
├── utils.py
├── logger.py
├── config.py
├── requirements.txt
└── README.md
```


## Environment

Python:

```
Python 3.9
```

Main libraries:

```
PyTorch
Torchvision
Scikit-learn
FastAPI
Uvicorn
Matplotlib
```


Install dependencies:

```bash
pip install -r requirements.txt
```


## Dataset

Dataset:

Oxford-IIIT Pet Dataset


包含：

- 37 个猫狗品种类别
- 训练集
- 测试集


数据通过 torchvision 自动下载：

```python
OxfordIIITPet(
    download=True
)
```


本项目使用：

```python
target_types="category"
```

因此任务为：

Image Classification


## Model

本项目使用：

ResNet18


来源：

ImageNet Pretrained Model


模型结构：

```
Input Image
      |
Resize 224x224
      |
ResNet18 Backbone
      |
Fully Connected Layer
      |
37 Classes
```


## Transfer Learning Experiments


### Experiment 1: Fine-tuning

加载 ImageNet 预训练权重：

```python
use_pretrained=True
```


训练策略：

- Backbone 可训练
- 全部参数参与优化
- 微调 ResNet18


结果：

```
Accuracy: 0.8855
```


Result:

![finetune](assets/finetune/confusion_matrix.png)



---


### Experiment 2: Frozen Backbone


训练策略：

冻结 ResNet18 Backbone：

```python
freeze_backbone=True
```


只训练：

```
Fully Connected Layer
```


结果：

```
Accuracy: 0.8297
```


Result:

![freeze](assets/freeze/confusion_matrix.png)



---

## Experiment Comparison


| Method | Backbone | Trainable Layers | Accuracy |
|---|---|---|---|
| Fine-tuning | ResNet18 | All layers | 0.8855 |
| Freeze | ResNet18 | FC only | 0.8297 |


![comparison](assets/comparison.png)



## Training


Run training:

```bash
python train.py
```


Training outputs:

```
outputs/
│
├── loss_curve.png
├── accuracy_curve.png
└── confusion_matrix.png
```


The project also supports:

- TensorBoard logging
- Early stopping
- Learning rate scheduler
- Model checkpoint saving


## Inference


Predict one image:

```bash
python infer.py
```


Example output:

```json
{
    "model": "resnet",
    "top3": [
        {
            "class": "Persian",
            "confidence": 0.98
        }
    ],
    "inference_time": 0.03
}
```


## FastAPI Deployment


Start API server:

```bash
uvicorn api:app --reload
```


Open browser:

```
http://127.0.0.1:8000
```


Web Demo:

![web_demo](assets/demo/web_demo.png)



API provides:

- Image upload
- Model prediction
- Top-3 confidence
- Inference time



## Features

Implemented:

- [x] PyTorch training pipeline
- [x] ResNet18 transfer learning
- [x] Fine-tuning experiment
- [x] Frozen backbone experiment
- [x] Confusion matrix evaluation
- [x] TensorBoard visualization
- [x] Model checkpoint saving
- [x] Single image inference
- [x] FastAPI deployment


## Future Improvements

Possible improvements:

- Add more data augmentation
- Use stronger backbone models
- Add Grad-CAM visualization
- Add Docker deployment
- Add model version management


## Author

白荣林

AI / Deep Learning Project