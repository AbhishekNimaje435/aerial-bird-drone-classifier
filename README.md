# Aerial Object Classification: Bird vs Drone

Aerial images ko **Bird** ya **Drone** mein classify karne ka deep learning project. Custom CNN aur transfer learning models (ResNet50, MobileNet, EfficientNetB0) ko compare kiya gaya hai, aur best model (MobileNet) Streamlit app mein deploy hai.

**Live App:** https://aerial-bird-drone-classifier-4bfcf9nqw2zpinp4pxjjn9.streamlit.app/

## Domain

Aerial Surveillance, Wildlife Monitoring, Security & Defense.

Drone aur bird ko correctly pehchanna airport bird-strike prevention, restricted airspace par drone alert, aur wildlife research ke liye zaroori hai.

## Dataset

Classification dataset, binary (bird / drone), RGB `.jpg` images.

| Split | Bird | Drone | Total |
|-------|------|-------|-------|
| Train | 1414 | 1248 | 2662 |
| Valid | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |

## Approach

1. **Preprocessing:** images ko 224×224 par resize kiya gaya, aur pixel values ko [0, 1] mein normalize kiya gaya.
2. **Augmentation** (sirf training set par): horizontal/vertical flip, rotation, zoom, translation (crop jaisa), brightness.
3. **Class weights** se mild class imbalance handle kiya gaya.
4. **Training callbacks:** EarlyStopping, ModelCheckpoint, ReduceLROnPlateau.
5. **Transfer learning:** do phases mein. Phase 1 mein base frozen, phase 2 mein top 30 layers fine-tune.

## Model Comparison

Test set par results (Colab T4 GPU):

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Valid F1 | Train Time |
|-------|---------------|----------------|-------------|---------|----------|------------|
| **MobileNet** | **0.991** | **0.989** | **0.989** | **0.989** | 0.971 | 14.7 min |
| ResNet50 | 0.819 | 0.748 | 0.883 | 0.810 | 0.815 | 16.3 min |
| Custom CNN | 0.800 | 0.807 | 0.713 | 0.757 | 0.753 | 8.9 min |
| EfficientNetB0 | 0.509 | - | - | - | - | - |

**Best model:** MobileNet, valid F1 ke basis par select kiya gaya (test set ko selection ke liye use nahi kiya gaya).

**EfficientNetB0 note:** Ye model train nahi ho paya, val accuracy lagbhag 0.5 par stuck raha. Ye probable tor par frozen base ke saath input normalization ke mismatch ki wajah se hai, kyunki EfficientNet ke Keras version mein internal rescaling hoti hai.

## Project Structure

```
aerial_project/
├── config.py              # paths, image size, batch size, class names
├── data_utils.py          # dataset loading, augmentation, tf.data pipeline
├── models.py              # custom CNN + transfer learning builders
├── train_utils.py         # compile, callbacks, class weights, history
├── train_custom_cnn.py    # step 1: custom CNN
├── train_transfer.py      # step 2: ResNet50, MobileNet, EfficientNetB0
├── evaluate_compare.py    # step 3: metrics, confusion matrix, comparison
├── app.py                 # step 4: Streamlit app
├── requirements.txt
├── models/                # trained models (MobileNet, Custom CNN)
└── reports/               # metrics, plots, comparison CSV
```

## Run Locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py
```

Training ke liye dataset `data/classification_dataset/{train,valid,test}/{bird,drone}` mein hona chahiye. Training Google Colab (GPU) par chalane ki recommendation hai.

## Run Order (Training)

```bash
python train_custom_cnn.py
python train_transfer.py
python evaluate_compare.py
```

## Tech Stack

Python, TensorFlow/Keras, scikit-learn, Streamlit, Google Colab, Git LFS (models ke liye).

## Author

Abhishek Nimaje
