import os
from datetime import datetime

# =========================
# 1. Training Config
# =========================
batch_size = 16
learning_rate = 0.0001
epochs = 20

# =========================
# 2. DataLoader Config
# =========================
num_workers = 2
pin_memory = False

# =========================
# 3. Scheduler Config
# =========================
step_size = 7
gamma = 0.1

# =========================
# 4. Early Stopping Config
# =========================
patience = 5

# =========================
# 5. Dataset Config
#数据集路径，表示当前工作目录下
# =========================
data_dir = "./data"

mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)

# 图片尺寸
image_size = 224

#以后改不同数据集的分类数只需要修改num_classes就行了
# Oxford Pet类别
classes = [
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Egyptian_Mau",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Russian_Blue",
    "Siamese",
    "Sphynx",
    "american_bulldog",
    "american_pit_bull_terrier",
    "basset_hound",
    "beagle",
    "boxer",
    "chihuahua",
    "english_cocker_spaniel",
    "english_setter",
    "german_shorthaired",
    "great_pyrenees",
    "havanese",
    "japanese_chin",
    "keeshond",
    "leonberger",
    "miniature_pinscher",
    "newfoundland",
    "pomeranian",
    "pug",
    "saint_bernard",
    "samoyed",
    "scottish_terrier",
    "shiba_inu",
    "staffordshire_bull_terrier",
    "wheaten_terrier",
    "yorkshire_terrier"
]

num_classes = len(classes)
# =========================
# 6. Model Config
# =========================
model_name = "resnet"
use_pretrained =True

# =========================
# Transfer Learning Config
# =========================
freeze_backbone = False

#显示模型版本

model_version = "1.0.0"

# =========================
# 7. Experiment Config
# =========================

if model_name == "cnn":

    experiment_name = "cnn"


elif (
    model_name == "resnet"
    and use_pretrained
    and freeze_backbone
):

    experiment_name = "resnet_freeze"


elif (
    model_name == "resnet"
    and use_pretrained
    and not freeze_backbone
):

    experiment_name = "resnet_finetune"


elif model_name == "resnet":
    # 没用使用预训练权重，所有的resnet的权重得重新训练获得
    experiment_name = "resnet_scratch"


else:

    raise ValueError(
        "Wrong model config"
    )

# =========================
# 8. Time Config
# =========================
time_str = datetime.now().strftime(
    "%Y%m%d-%H%M%S"
)

# =========================
# 9. Path Config
# =========================
checkpoint_dir = "checkpoints"

output_dir = (
    f"outputs/{experiment_name}"
)

log_dir = (
    f"runs/{experiment_name}_{time_str}"
)

model_save_path = (
    f"{checkpoint_dir}/{experiment_name}.pth"
)

loss_curve_path = (
    f"{output_dir}/loss_curve.png"
)

acc_curve_path = (
    f"{output_dir}/accuracy_curve.png"
)

cm_path = (
    f"{output_dir}/confusion_matrix.png"
)

# =========================
# 10. Random Seed
# =========================
seed = 42

