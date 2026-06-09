# evaluate.py

import torch

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from utils import (
    plot_confusion_matrix,
    compute_per_class_accuracy
)


# =========================
# Evaluate Function
# =========================
def evaluate_model(
        model,
        dataloader,
        device,
        classes,
        cm_save_path=None
):

    # =========================
    # Evaluation Mode
    # =========================
    model.eval()

    all_preds = []

    all_labels = []

    # =========================
    # Inference
    # =========================
    with torch.no_grad():

        for imgs, labels in dataloader:

            imgs = imgs.to(device)

            labels = labels.to(device)

            outputs = model(imgs)

            preds = outputs.argmax(1)

            all_preds.extend(
                preds.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    # =========================
    # Accuracy
    # =========================
    acc = accuracy_score(
        all_labels,
        all_preds
    )

    print(f"\nAccuracy: {acc:.4f}")

    # =========================
    # Confusion Matrix
    # =========================
    cm = confusion_matrix(
        all_labels,
        all_preds
    )

    # =========================
    # Save Confusion Matrix
    # =========================
    if cm_save_path is not None:

        plot_confusion_matrix(
            y_true=all_labels,
            y_pred=all_preds,
            classes=classes,
            save_path=cm_save_path
        )

    # =========================
    # Per-Class Accuracy
    # =========================
    acc_dict = compute_per_class_accuracy(
        cm,
        classes
    )

    print("\nPer-Class Accuracy:")

    for k, v in acc_dict.items():

        print(f"{k}: {v:.4f}")

    # =========================
    # Classification Report
    # =========================
    report = classification_report(
        all_labels,
        all_preds,
        target_names=classes
    )

    print("\nClassification Report:")

    print(report)

    # =========================
    # Return Results
    # =========================
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "per_class_accuracy": acc_dict,
        "report": report
    }