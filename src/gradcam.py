import json
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from data import DATA, IMG_SIZE, load_image

model = tf.keras.models.load_model("models/final.keras")
with open("models/threshold.json") as f:
    threshold = json.load(f)["threshold"]

grad_model = tf.keras.Model(
    model.input, [model.get_layer("top_activation").output, model.output])

def gradcam(img):
    """Return a heatmap (0 to 1) and the pneumonia score for one image."""
    with tf.GradientTape() as tape:
        conv, pred = grad_model(img[None])
        score = pred[:, 0]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = tf.image.resize(cam[..., None], IMG_SIZE)[..., 0].numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, float(pred[0, 0])

def main():
    files = [(label, f) for label in ["NORMAL", "PNEUMONIA"]
             for f in sorted((DATA / "test" / label).glob("*.jpeg"))[:4]]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (label, f) in zip(axes.ravel(), files):
        img, _ = load_image(str(f), 0)
        cam, p = gradcam(img)
        ax.imshow(img.numpy().astype(np.uint8))
        ax.imshow(cam, cmap="jet", alpha=0.35)
        guess = "PNEUMONIA" if p >= threshold else "NORMAL"
        ax.set_title(f"True: {label}\nPred: {guess} ({p:.2f})")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("gradcam.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()