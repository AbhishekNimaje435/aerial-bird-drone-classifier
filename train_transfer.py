import config as C
from data_utils import load_datasets
from models import build_transfer
from train_utils import run_training

FINE_TUNE_LAYERS = 30  # unfreeze only the last N layers in phase 2


def main():
    train_ds, valid_ds, _ = load_datasets(augment=True)

    for name in ["resnet50", "mobilenet", "efficientnetb0"]:
        print(f"\n===== {name} =====")
        model, base = build_transfer(name)

        # Phase 1: frozen base, train the head only
        run_training(name, model, train_ds, valid_ds,
                     epochs=10, lr=1e-3, tag="_phase1")

        # Phase 2: unfreeze the top layers and fine-tune with a small LR
        base.trainable = True
        for layer in base.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False
        run_training(name, model, train_ds, valid_ds,
                     epochs=C.EPOCHS // 2, lr=1e-5, tag="_phase2")


if __name__ == "__main__":
    main()
