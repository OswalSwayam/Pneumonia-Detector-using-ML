from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers
from data import get_data, IMG_SIZE

def build_model():
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet",
        input_shape=(*IMG_SIZE, 3))
    base.trainable = False   # freeze the pretrained layers

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(base.input, out)

if __name__ == "__main__":
    train_ds, val_ds, test_ds, class_weight = get_data()

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.AUC(name="auc")])

    Path("models").mkdir(exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=3,
            restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            "models/frozen.keras", monitor="val_auc", mode="max",
            save_best_only=True),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=10,
              class_weight=class_weight, callbacks=callbacks)