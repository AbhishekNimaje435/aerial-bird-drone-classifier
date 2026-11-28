from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Folder layout expected:
# data/classification_dataset/train/{bird,drone}
# data/classification_dataset/valid/{bird,drone}
# data/classification_dataset/test/{bird,drone}
DATA_DIR = ROOT / "data" / "classification_dataset"
TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"
TEST_DIR = DATA_DIR / "test"

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

# flow order is alphabetical: bird = 0, drone = 1
CLASS_NAMES = ["bird", "drone"]
