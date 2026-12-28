import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_curve)
from data import get_data

train_ds, val_ds, test_ds, class_weight = get_data()
model = tf.keras.models.load_model("models/frozen.keras")

# unfreeze the top 20 EfficientNet layers + our 3 head layers
for i, layer in enumerate(model.layers):
    top = i >= len(model.layers) - 23
    layer.trainable = top and not isinstance(
        layer, tf.keras.layers.BatchNormalization)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),   # 100x smaller than before
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.Recall(name="recall"),
             tf.keras.metrics.AUC(name="auc")])

model.fit(train_ds, validation_data=val_ds, epochs=8,
          class_weight=class_weight,
          callbacks=[tf.keras.callbacks.EarlyStopping(
              monitor="val_auc", mode="max", patience=3,
              restore_best_weights=True)])
model.save("models/final.keras")

def predict(ds):
    y = np.concatenate([labels.numpy() for _, labels in ds])
    return y, model.predict(ds).ravel()

# pick the highest threshold that still gives 98% recall on validation
y_val, p_val = predict(val_ds)
_, recall, thresholds = precision_recall_curve(y_val, p_val)
threshold = float(thresholds[recall[:-1] >= 0.98].max())
with open("models/threshold.json", "w") as f:
    json.dump({"threshold": threshold}, f)

# final test
y_test, p_test = predict(test_ds)
pred = (p_test >= threshold).astype(int)
print("Threshold:", threshold)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred,
                            target_names=["NORMAL", "PNEUMONIA"]))