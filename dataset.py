# dataset.py

from torch.utils.data import DataLoader
from torchvision.datasets import OxfordIIITPet
from torchvision import transforms


from config import (
    data_dir,
    mean,
    std,
    pin_memory,
    image_size
)



# =========================
# Train Transform
# =========================

train_transform = transforms.Compose([

    # ImageNet模型输入尺寸
    transforms.Resize(
        (image_size, image_size)
    ),

    # 数据增强
    transforms.RandomHorizontalFlip(),
    # 随机旋转
    transforms.RandomRotation(
        10
    ),
    # 色彩抖动
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),


    transforms.ToTensor(),


    transforms.Normalize(
        mean,
        std
    )
])



# =========================
# Val Transform
# =========================

val_transform = transforms.Compose([


    transforms.Resize(
        (image_size, image_size)
    ),


    transforms.ToTensor(),


    transforms.Normalize(
        mean,
        std
    )

])




# =========================
# Get DataLoader
# =========================

def get_dataloader(
        batch_size,
        num_workers=2
):

    # 其实Oxford Pet 一个数据集可以做两个任务；一个是分类一个是分割，target_types="category"意思是返回的数据适合做分类
    # target_types="segmentation"意思是返回的数据适合做分割

    # Train Dataset

    train_dataset = OxfordIIITPet(

        root=data_dir,

        split="trainval",

        target_types="category",

        download=True,

        transform=train_transform
    )



    # Test Dataset

    val_dataset = OxfordIIITPet(

        root=data_dir,

        split="test",

        target_types="category",

        download=True,

        transform=val_transform
    )



    # Train Loader

    train_loader = DataLoader(

        train_dataset,

        batch_size=batch_size,

        shuffle=True,

        num_workers=num_workers,

        pin_memory=pin_memory
    )



    # Validation Loader

    val_loader = DataLoader(

        val_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=num_workers,

        pin_memory=pin_memory
    )


    return train_loader, val_loader