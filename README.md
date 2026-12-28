# Pneumonia Detector using CNN 🫁

A transfer-learning CNN (Convolutional Neural Network) that classifies chest X-rays as **Normal** or **Pneumonia**, with Grad-CAM heatmaps showing where the model looks and a small Streamlit app.

> ⚠️ **Learning project only.** This is not a medical device and must not be used for diagnosis.

## Features

- EfficientNetB0 pretrained on ImageNet, then fine-tuned
- Patient-wise train/validation split (based on filenames) to reduce data leakage
- Decision threshold chosen on validation data, targeting at least 98% recall
- Upload-and-predict web app

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kaggle (5,863 images, 2 classes). It is downloaded automatically with `kagglehub` and is not included in this repository.

The original `val` folder is very small, so `train` and `val` are merged and split again. The `test` folder is kept separate.

## Results

Test set of 624 images, threshold ≈ 0.104:

| Class     | Precision | Recall | F1-score | Images |
|-----------|-----------|--------|----------|--------|
| Normal    | 0.97      | 0.46   | 0.63     | 234    |
| Pneumonia | 0.75      | 0.99   | 0.86     | 390    |

**Accuracy:** 0.79

| Actual \ Predicted | Normal | Pneumonia |
|--------------------|--------|-----------|
| **Normal**         | 108    | 126       |
| **Pneumonia**      | 3      | 387       |

The model missed only 3 of 390 pneumonia cases, but raised a false alarm on 126 of 234 normal X-rays. Recall was prioritised because a missed pneumonia costs more than a false alarm.

## Grad-CAM

![Grad-CAM heatmaps](gradcam.png)

Red areas pushed the model toward "pneumonia". Each heatmap is scaled to its own maximum, so colours are not comparable between images.

## Project Structure

```
├── src/
│   ├── data.py        # loading, splitting, augmentation
│   ├── model.py       # Train the frozen model
│   ├── finetune.py    # Fine-tune, pick threshold, evaluate
│   ├── gradcam.py     # Heatmaps
│   ├── app.py         # Streamlit app
│   └── samples.py     # Copy sample test images to web app
├── models/            # created by training (*.keras files are not committed)
├── gradcam.png
├── requirements.txt
└── README.md
```

## How to Run

Use Python 3.12 and run all commands from the project folder.

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/data.py            # 1. Load the datasets
python src/model.py           # 2. Train frozen model
python src/finetune.py        # 3. fine-tune and evaluate
python src/gradcam.py         # 4. heatmaps
python src/samples.py         # 5. sample images for the app
streamlit run src/app.py      # 6. start the app
```
On a CPU, each epoch may take several minutes. 
The test set stays untouched until the model is final.
Results may differ slightly between training runs.

## Limitations

- The X-rays come from young children, so the model should not be expected to work on adults.
- Many normal X-rays are wrongly flagged as pneumonia.
- Some Grad-CAM heatmaps highlight areas outside the lungs, which suggests the model may rely on shortcuts.
- The model has not been tested on data from other hospitals.
- Any uploaded image gets a Normal or Pneumonia label, even if it is not a chest X-ray.

## Tech Stack

Python, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib, Pillow, Streamlit

## Credits

- **Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), shared on Kaggle by Paul Mooney.
- **Original data:** Kermany, D., Zhang, K., & Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data, V2. [doi:10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2) (CC BY 4.0).
- **Research paper:** Kermany, D. et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 172(5).
- **Reference:** [Keras pneumonia classification example](https://keras.io/examples/vision/xray_classification_with_tpus/) by Amy MiHyun Jang.
