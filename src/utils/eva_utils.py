import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score

def compute_metrics(preds, labels, num_classes):
    preds = preds.numpy().flatten()
    labels = labels.numpy().flatten()

    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    PA = np.diag(cm).sum() / cm.sum()
    IoUs = []
    CA = []

    for i in range(num_classes):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        denom = TP + FP + FN
        IoU = TP / denom if denom != 0 else 0
        IoUs.append(IoU)

        total = cm[i, :].sum()
        ca = TP / total if total != 0 else 0
        CA.append(ca)

    mIoU = np.mean(IoUs)
    mean_CA = np.mean(CA)
    kappa = cohen_kappa_score(labels, preds)

    return {
        "PA": PA,
        "mIoU": mIoU,
        "CA": mean_CA,
        "Kappa": kappa
    }
