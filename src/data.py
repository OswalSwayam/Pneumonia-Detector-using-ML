from pathlib import Path
import kagglehub
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

IMG_SIZE = (224, 224)
BATCH = 32
DATA = Path(kagglehub.dataset_download(
    "paultimothymooney/chest-xray-pneumonia")) / "chest_xray"

def list_files(splits):
    files, labels, patients = [], [], []
    for split in splits:
        for label, name in enumerate(["NORMAL", "PNEUMONIA"]):
            for f in sorted((DATA / split / name).glob("*.jpeg")):
                files.append(str(f))
                labels.append(label)
                # person12_virus_3 -> person12, IM-0115-0001 -> IM-0115
                patients.append(f.stem.split("_")[0] if label == 1
                                else f.stem.rsplit("-", 1)[0])
    return np.array(files), np.array(labels), np.array(patients)

def load_image(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, IMG_SIZE), label  # keep 0-255 for EfficientNet

augment = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.03),   # about 11 degrees
    tf.keras.layers.RandomZoom(0.1),
])

def make_ds(files, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((files, labels))
    if training:
        ds = ds.shuffle(len(files), seed=42)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH)
    if training:
        ds = ds.map(lambda x, y: (augment(x, training=True), y))
    return ds.prefetch(tf.data.AUTOTUNE)

def get_data():
    X, y, groups = list_files(["train", "val"])
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    tr, va = next(splitter.split(X, y, groups))

    counts = np.bincount(y[tr])
    class_weight = {i: len(tr) / (2 * c) for i, c in enumerate(counts)}

    X_test, y_test, _ = list_files(["test"])
    return (make_ds(X[tr], y[tr], training=True),
            make_ds(X[va], y[va]),
            make_ds(X_test, y_test),
            class_weight)

if __name__ == "__main__":
    train_ds, val_ds, test_ds, class_weight = get_data()
    print("Class weights:", class_weight)
    images, labels = next(iter(train_ds))
    print("Batch:", images.shape, labels.shape)