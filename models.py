from tensorflow import keras
from tensorflow.keras import layers

import config as C

INPUT_SHAPE = (*C.IMG_SIZE, 3)


def build_custom_cnn():
    inputs = keras.Input(shape=INPUT_SHAPE)
    x = layers.Rescaling(1.0 / 255)(inputs)  # normalize to [0, 1]

    for filters in [32, 64, 128, 256]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)  # 0 = bird, 1 = drone

    return keras.Model(inputs, outputs, name="custom_cnn")


BASES = {
    "resnet50": keras.applications.ResNet50,
    "mobilenet": keras.applications.MobileNet,
    "efficientnetb0": keras.applications.EfficientNetB0,
}


def build_transfer(name):
    base = BASES[name](include_top=False, weights="imagenet", input_shape=INPUT_SHAPE)
    base.trainable = False  # phase 1: train only the head

    inputs = keras.Input(shape=INPUT_SHAPE)
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return keras.Model(inputs, outputs, name=name), base
