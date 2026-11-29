# Aerial Object Classification: Bird vs Drone

A deep learning project that classifies aerial images as **Bird** or **Drone**. A custom CNN and three transfer learning models (ResNet50, MobileNet, EfficientNetB0) were trained and compared. The best model, MobileNet, is deployed in two web apps.

## Live Apps

- **Render (FastAPI + custom frontend):** https://aerial-bird-drone-classifier.onrender.com/
- **Streamlit Cloud:** https://aerial-bird-drone-classifier-4bfcf9nqw2zpinp4pxjjn9.streamlit.app/

The Render app may take 30-60 seconds to load the first time, because the free plan puts the server to sleep when it is idle.

## Domain

Aerial Surveillance, Wildlife Monitoring, Security and Defense.

Reliably telling birds from drones is useful for airport bird-strike prevention, drone alerts in restricted airspace, and wildlife research.

## Dataset

Binary classification dataset (bird / drone) with RGB `.jpg` images.

| Split | Bird | Drone | Total |
|-------|------|-------|-------|
| Train | 1414 | 1248 | 2662 |
| Valid | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |

The 2662 training images were generated from 1530 original photos, because the dataset was exported with augmented copies (Roboflow). A filename-based check found no original image shared between the train, validation and test sets.

## Approach

1. **Preprocessing:** images are resized to 224 x 224 and pixel values are normalized to [0, 1].
2. **Augmentation** (training set only): horizontal and vertical flip, rotation, zoom, translation (a shift-based crop), and brightness changes.
3. **Class weights** to handle the mild class imbalance.
4. **Training callbacks:** EarlyStopping, ModelCheckpoint and ReduceLROnPlateau.
5. **Transfer learning in two phases:** Phase 1 trains the new head with the base frozen. Phase 2 fine-tunes the top 30 layers.

## Model Comparison

Test set results (Colab Tesla T4 GPU):

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Valid F1 | Train Time |
|-------|---------------|----------------|-------------|---------|----------|------------|
| **MobileNet** | **0.991** | **0.989** | **0.989** | **0.989** | 0.971 | 14.7 min |
| ResNet50 | 0.819 | 0.748 | 0.883 | 0.810 | 0.815 | 16.3 min |
| Custom CNN | 0.800 | 0.807 | 0.713 | 0.757 | 0.753 | 8.9 min |
| EfficientNetB0 | 0.509 | - | - | - | - | - |

**Best model:** MobileNet, selected by validation F1. The test set was not used for model selection.

**EfficientNetB0 note:** This model did not learn. Validation accuracy stayed around 0.5. The most likely cause is an input mismatch: the Keras EfficientNet implementation includes its own rescaling and expects raw 0-255 pixel values, while this project scales inputs to [0, 1].

## Project Structure

```
aerial-bird-drone-classifier/
├── app.py                 # Streamlit app
├── server.py              # FastAPI backend (Render)
├── static/                # Frontend for Render (index.html, style.css, script.js)
├── config.py              # paths, image size, batch size, class names
├── data_utils.py          # dataset loading, augmentation, tf.data pipeline
├── models.py              # custom CNN and transfer learning builders
├── train_utils.py         # compile, callbacks, class weights, history
├── train_custom_cnn.py    # step 1: train custom CNN
├── train_transfer.py      # step 2: train ResNet50, MobileNet, EfficientNetB0
├── evaluate_compare.py    # step 3: metrics, confusion matrix, comparison
├── requirements.txt
└── models/                # trained models (MobileNet, Custom CNN), stored with Git LFS
```

## Run Locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

streamlit run app.py         # Streamlit app
uvicorn server:app --reload  # FastAPI app (http://127.0.0.1:8000)
```

Training requires the dataset in `data/classification_dataset/{train,valid,test}/{bird,drone}`. Training on Google Colab with a GPU is recommended.

## Training

```bash
python train_custom_cnn.py
python train_transfer.py
python evaluate_compare.py
```

## Tech Stack

Python, TensorFlow/Keras, scikit-learn, FastAPI, Streamlit, Google Colab, Git LFS (for model files), Render, Streamlit Community Cloud.

## Author

Abhishek Nimaje
