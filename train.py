import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (128, 128)
BATCH = 32
EPOCHS = 5
DATA = "dataset"

def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        f"{DATA}/{split}",
        image_size=IMG_SIZE,
        batch_size=BATCH,
        label_mode="binary",
        shuffle=shuffle
    )

train_ds = load("train", True)
valid_ds = load("valid", False)
test_ds = load("test", False)

print("Classes:", train_ds.class_names)  # fake=0, real=1

base = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base.trainable = False

model = models.Sequential([
    layers.Input(shape=IMG_SIZE + (3,)),
    layers.RandomFlip("horizontal"),
    layers.Rescaling(1 / 127.5, offset=-1),
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(train_ds, validation_data=valid_ds, epochs=EPOCHS)

loss, accuracy = model.evaluate(test_ds)
print(f"Test accuracy: {accuracy:.2%}")

y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds]).astype(int)
y_pred = (model.predict(test_ds).ravel() > 0.5).astype(int)
print("Confusion matrix:")
print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=["fake", "real"]))

model.save("deepfake_model.keras")
print("Saved model: deepfake_model.keras")
