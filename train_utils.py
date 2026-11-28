import json
import time

from tensorflow import keras

import config as C
from data_utils import count_images


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )


def get_callbacks(name):
    C.MODELS_DIR.mkdir(exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            C.MODELS_DIR / f"{name}.keras", monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]


def class_weights():
    # Handles mild class imbalance (train: bird 1414, drone 1248)
    counts = count_images(C.TRAIN_DIR)
    total = sum(counts.values())
    n_classes = len(counts)
    return {
        i: total / (n_classes * counts[cls])
        for i, cls in enumerate(C.CLASS_NAMES)
    }


def run_training(name, model, train_ds, valid_ds, epochs, lr, tag=""):
    compile_model(model, lr)
    start = time.time()
    hist = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=epochs,
        class_weight=class_weights(),
        callbacks=get_callbacks(name),
    )
    seconds = time.time() - start

    C.REPORTS_DIR.mkdir(exist_ok=True)
    data = {
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "train_seconds": seconds,
    }
    (C.REPORTS_DIR / f"{name}{tag}_history.json").write_text(json.dumps(data, indent=2))
    return hist
