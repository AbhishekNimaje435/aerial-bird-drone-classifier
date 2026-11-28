import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as C

AUTOTUNE = tf.data.AUTOTUNE

# Augmentation: rotation, flipping, zoom, brightness, and shift-based cropping.
# Applied only to the training set.
augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomBrightness(0.2),
    ],
    name="augmentation",
)


def _load(folder, shuffle):
    return keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="binary",
        image_size=C.IMG_SIZE,
        batch_size=C.BATCH_SIZE,
        shuffle=shuffle,
        seed=C.SEED,
    )


def load_datasets(augment=True):
    train = _load(C.TRAIN_DIR, shuffle=True)
    valid = _load(C.VALID_DIR, shuffle=False)
    test = _load(C.TEST_DIR, shuffle=False)

    if augment:
        train = train.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )

    return train.prefetch(AUTOTUNE), valid.prefetch(AUTOTUNE), test.prefetch(AUTOTUNE)


def count_images(folder):
    return {
        cls: len(list((folder / cls).glob("*.jpg")))
        for cls in C.CLASS_NAMES
    }
