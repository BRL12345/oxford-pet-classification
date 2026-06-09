# infer.py

import torch
import time
from PIL import Image
from torchvision import transforms

from config import *


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# Create Model
if model_name == "cnn":

    from models.cnn import CNNModel

    model = CNNModel(
        num_classes=num_classes
    )

elif model_name == "resnet":

    from models.resnet import ResNetModel

    model = ResNetModel(
        num_classes=num_classes,
        use_pretrained=use_pretrained,
        freeze_backbone=freeze_backbone
    )

else:

    raise ValueError(
        f"Unsupported model_name: {model_name}"
    )

checkpoint = torch.load(
    model_save_path,
    map_location=device
)

model.load_state_dict(checkpoint)

model.to(device)

model.eval()

# infer.py需要写transform的操作，因为是一张图片没有Dataloader，所以没有dataset
# Transform
transform = transforms.Compose([

    transforms.Resize((image_size, image_size)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean,
        std
    )
])

def predict_image(image):

    image = (
        transform(
            image.convert("RGB")
        )
        .unsqueeze(0)
        .to(device)
    )

    start_time = time.time()

    with torch.no_grad():

        outputs = model(image)

        probs = torch.softmax(
            outputs,
            dim=1
        )

        top3_prob, top3_idx = torch.topk(
            probs,
            k=3,
            dim=1
        )

    elapsed_time = (
        time.time() - start_time
    )

    results = []

    for score, idx in zip(
            top3_prob[0],
            top3_idx[0]
    ):

        results.append({

            "class":
                classes[idx.item()],

            "confidence":
                round(
                    float(score.item()),
                    4
                )
        })

    return {

        "model":
            model_name,

        "top3":
            results,

        "inference_time":
            round(elapsed_time, 4)

    }

if __name__ == "__main__":
    image_path = "test.jpg"

    image = Image.open(
        image_path
    )

    result = predict_image(image)

    print(result)