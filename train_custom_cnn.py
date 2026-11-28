import config as C
from data_utils import load_datasets
from models import build_custom_cnn
from train_utils import run_training


def main():
    train_ds, valid_ds, _ = load_datasets(augment=True)
    model = build_custom_cnn()
    model.summary()
    run_training("custom_cnn", model, train_ds, valid_ds, epochs=C.EPOCHS, lr=1e-3)
    print("Saved to models/custom_cnn.keras")


if __name__ == "__main__":
    main()
