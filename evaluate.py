import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import itertools

MODEL_PATH = "tomato_classifier.keras"
TEST_DIR   = "Data/Test"
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32

model = tf.keras.models.load_model(MODEL_PATH)

test_datagen = ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

class_names = list(test_gen.class_indices.keys())
print("Classes:", test_gen.class_indices)

preds = (model.predict(test_gen) > 0.5).astype(int).flatten()
labels = test_gen.classes

print("\nClassification Report:")
print(classification_report(labels, preds, target_names=class_names))

# ── Plot Confusion Matrix ────────────────────────────────
cm = confusion_matrix(labels, preds)

plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = range(len(class_names))
plt.xticks(tick_marks, class_names)
plt.yticks(tick_marks, class_names)

for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(j, i, str(cm[i, j]),
             horizontalalignment="center",
             color="white" if cm[i, j] > cm.max() / 2 else "black")

plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()
print("Confusion matrix saved to confusion_matrix.png")