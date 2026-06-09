# =========================
# 1. Import
# =========================
import os
import matplotlib

import torch
from torch.utils.tensorboard import SummaryWriter

from config import *

from dataset import get_dataloader

from utils import (
    set_seed,
    save_model,
    plot_loss_curve,
    plot_acc_curve,
    save_results
)

from evaluate import evaluate_model

from logger import create_logger

# matplotlib backend
matplotlib.use("Agg")

# 防止 MKL 冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# =========================
# 2. Main
# =========================
def main():

    # =========================
    # 2.1 Seed
    # =========================
    set_seed(seed)

    # =========================
    # Auto Create Directories
    # =========================
    os.makedirs(
        checkpoint_dir,
        exist_ok=True
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    os.makedirs(
        log_dir,
        exist_ok=True
    )

    # =========================
    # 2.2 TensorBoard
    # =========================
    writer = SummaryWriter(
        log_dir=log_dir
    )

    # =========================
    # 2.3 Logger
    # =========================
    logger = create_logger(
        output_dir
    )

    logger.info(
        f"TensorBoard Log Dir: {log_dir}"
    )

    # =========================
    # 2.4 Device
    # =========================
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    logger.info(
        f"Using Device: {device}"
    )

    logger.info(
        f"Experiment: {experiment_name}"
    )

    # =========================
    # 2.5 DataLoader
    # =========================
    train_loader, val_loader = get_dataloader(
        batch_size=batch_size,
        num_workers=num_workers
    )

    # =========================
    # 2.6 Create Model
    # =========================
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
            "Wrong model_name"
        )

    model = model.to(device)

    # =========================
    # 2.7 Loss Function
    # =========================
    loss_fn = torch.nn.CrossEntropyLoss()

    # =========================
    # 2.8 Optimizer
    # =========================
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # =========================
    # 2.9 Scheduler
    # =========================
    scheduler = (
        torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
    )

    # =========================
    # 2.10 Early Stopping
    # =========================
    best_val_loss = float("inf")

    counter = 0

    # =========================
    # 2.11 Metric Record
    # =========================
    train_loss_list = []

    val_loss_list = []

    train_acc_list = []

    val_acc_list = []

    # =========================
    # 3. Training Loop
    # =========================
    for epoch in range(epochs):

        logger.info(
            f"Epoch [{epoch+1}/{epochs}]"
        )

        # =========================
        # Train
        # =========================
        model.train()

        train_loss = 0

        correct = 0

        total = 0

        for imgs, labels in train_loader:

            imgs = imgs.to(device)

            labels = labels.to(device)

            outputs = model(imgs)

            loss = loss_fn(
                outputs,
                labels
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

            preds = outputs.argmax(1)

            correct += (
                preds == labels
            ).sum().item()

            total += labels.size(0)

        train_loss /= len(
            train_loader
        )

        train_acc = (
            correct / total
        )

        # =========================
        # Validation
        # =========================
        model.eval()

        val_loss = 0

        correct = 0

        total = 0

        with torch.no_grad():

            for imgs, labels in val_loader:

                imgs = imgs.to(device)

                labels = labels.to(device)

                outputs = model(imgs)

                loss = loss_fn(
                    outputs,
                    labels
                )

                val_loss += loss.item()

                preds = outputs.argmax(1)

                correct += (
                    preds == labels
                ).sum().item()

                total += labels.size(0)

        val_loss /= len(
            val_loader
        )

        val_acc = (
            correct / total
        )

        # =========================
        # Save Metrics
        # =========================
        train_loss_list.append(
            train_loss
        )

        val_loss_list.append(
            val_loss
        )

        train_acc_list.append(
            train_acc
        )

        val_acc_list.append(
            val_acc
        )

        # =========================
        # Logger
        # =========================
        logger.info(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        # =========================
        # TensorBoard
        # =========================
        writer.add_scalar(
            "Loss/Train",
            train_loss,
            epoch
        )

        writer.add_scalar(
            "Loss/Val",
            val_loss,
            epoch
        )

        writer.add_scalar(
            "Accuracy/Train",
            train_acc,
            epoch
        )

        writer.add_scalar(
            "Accuracy/Val",
            val_acc,
            epoch
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        writer.add_scalar(
            "Learning_Rate",
            current_lr,
            epoch
        )

        # =========================
        # Early Stopping
        # =========================
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            counter = 0

            save_model(
                model,
                model_save_path
            )

            logger.info(
                "Best model saved"
            )

        else:

            counter += 1

            logger.info(
                f"EarlyStopping "
                f"{counter}/{patience}"
            )

            if counter >= patience:

                logger.info(
                    "Training stopped"
                )

                break

        # =========================
        # Scheduler
        # =========================
        scheduler.step()

    # =========================
    # 4. Load Best Model
    # =========================
    model.load_state_dict(
        torch.load(
            model_save_path,
            map_location=device
        )
    )

    logger.info(
        "Best model loaded"
    )

    # =========================
    # 5. Plot Curves
    # =========================
    plot_loss_curve(
        train_loss_list,
        val_loss_list,
        loss_curve_path
    )

    plot_acc_curve(
        train_acc_list,
        val_acc_list,
        acc_curve_path
    )

    # =========================
    # 6. Evaluate
    # =========================

    evaluate_model(
        model=model,
        dataloader=val_loader,
        device=device,
        classes=classes,
        cm_save_path=cm_path
    )

    # =========================
    # 7. Save Results
    # =========================
    save_results(
        output_dir,
        experiment_name,
        train_acc_list,
        val_acc_list,
        best_val_loss
    )

    logger.info(
        "Training Finished!"
    )

    writer.close()


# =========================
# Program Entry
# =========================
if __name__ == "__main__":

    main()