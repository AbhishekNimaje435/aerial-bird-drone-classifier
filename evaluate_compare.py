import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras

import config as C
from data_utils import load_datasets


def get_labels_and_probs(model, ds):
    y_true = np.concatenate([y.numpy() for _, y in ds]).astype(int).ravel()
    y_prob = model.predict(ds, verbose=0).ravel()
    return y_true, y_prob


def metrics(y_true, y_prob):
    y_hat = (y_prob > 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_hat),
        "precision": precision_score(y_true, y_hat),
        "recall": recall_score(y_true, y_hat),
        "f1": f1_score(y_true, y_hat),
    }


def plot_confusion(name, y_true, y_hat):
    cm = confusion_matrix(y_true, y_hat)
    plt.figure(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=C.CLASS_NAMES, yticklabels=C.CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix: {name}")
    plt.tight_layout()
    plt.savefig(C.REPORTS_DIR / f"{name}_confusion.png", dpi=120)
    plt.close()


def plot_curves(hist_path):
    data = json.loads(hist_path.read_text())["history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, ax in zip(["accuracy", "loss"], axes):
        ax.plot(data[key], label="train")
        ax.plot(data[f"val_{key}"], label="validation")
        ax.set_title(key.capitalize())
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.suptitle(hist_path.stem)
    plt.tight_layout()
    plt.savefig(C.REPORTS_DIR / f"{hist_path.stem}_curves.png", dpi=120)
    plt.close()


def main():
    C.REPORTS_DIR.mkdir(exist_ok=True)
    _, valid_ds, test_ds = load_datasets(augment=False)

    rows = []
    for path in sorted(C.MODELS_DIR.glob("*.keras")):
        name = path.stem
        print(f"Evaluating {name} ...")
        model = keras.models.load_model(path)

        y_v, p_v = get_labels_and_probs(model, valid_ds)
        y_t, p_t = get_labels_and_probs(model, test_ds)

        valid_m = metrics(y_v, p_v)
        test_m = metrics(y_t, p_t)

        y_hat = (p_t > 0.5).astype(int)
        plot_confusion(name, y_t, y_hat)
        report = classification_report(y_t, y_hat, target_names=C.CLASS_NAMES)
        (C.REPORTS_DIR / f"{name}_report.txt").write_text(report)

        seconds = sum(
            json.loads(f.read_text())["train_seconds"]
            for f in C.REPORTS_DIR.glob(f"{name}*_history.json")
        )

        rows.append({
            "model": name,
            "test_accuracy": round(test_m["accuracy"], 4),
            "test_precision": round(test_m["precision"], 4),
            "test_recall": round(test_m["recall"], 4),
            "test_f1": round(test_m["f1"], 4),
            "valid_f1": round(valid_m["f1"], 4),
            "generalization_gap": round(valid_m["f1"] - test_m["f1"], 4),
            "train_minutes": round(seconds / 60, 2),
        })

    for f in C.REPORTS_DIR.glob("*_history.json"):
        plot_curves(f)

    df = pd.DataFrame(rows).sort_values("valid_f1", ascending=False)
    df.to_csv(C.REPORTS_DIR / "model_comparison.csv", index=False)
    print("\n", df.to_string(index=False))
    print("\nBest model (selected by validation F1):", df.iloc[0]["model"])
    print("Reports saved in reports/")


if __name__ == "__main__":
    main()
