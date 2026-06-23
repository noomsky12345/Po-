import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV3Small
import numpy as np
import matplotlib.pyplot as plt
import os

# ==================================================
# ตั้งค่า
# ==================================================
DATASET_DIR = r"G:\GPA\rice_dataset_clean"   # <-- path dataset
MODEL_OUTPUT = r"G:\GPA\rice_model"          # <-- บันทึก model ที่นี่
IMG_SIZE     = 224
BATCH_SIZE   = 32
EPOCHS       = 20
# ==================================================

print("✅ TensorFlow version:", tf.__version__)
print("📁 Dataset:", DATASET_DIR)

# โหลด dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
NUM_CLASSES  = len(class_names)
print(f"📊 คลาสทั้งหมด ({NUM_CLASSES}):", class_names)

# เพิ่มความเร็วโหลดภาพ
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.1),
])

# สร้าง Model (MobileNetV3Small)
base_model = MobileNetV3Small(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # freeze base ก่อน

inputs  = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x       = data_augmentation(inputs)
x       = tf.keras.applications.mobilenet_v3.preprocess_input(x)
x       = base_model(x, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model   = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# Train รอบแรก (base frozen)
print("\n🚀 เริ่ม Train รอบที่ 1 (Frozen base)...")
history1 = model.fit(train_ds, validation_data=val_ds, epochs=10)

# Fine-tune: unfreeze 30 layer สุดท้าย
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\n🔥 เริ่ม Fine-tuning รอบที่ 2...")
history2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# บันทึก model
os.makedirs(MODEL_OUTPUT, exist_ok=True)
model.save(os.path.join(MODEL_OUTPUT, "rice_model.keras"))
print(f"\n✅ บันทึก model แล้วที่: {MODEL_OUTPUT}")

# แปลงเป็น TFLite
print("\n⚙️  กำลังแปลงเป็น TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # quantize ให้ขนาดเล็กลง
tflite_model = converter.convert()

tflite_path = os.path.join(MODEL_OUTPUT, "rice_model.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
print(f"✅ TFLite model: {tflite_path}")
print(f"📦 ขนาดไฟล์: {size_mb:.2f} MB")

# บันทึก class names
labels_path = os.path.join(MODEL_OUTPUT, "labels.txt")
with open(labels_path, "w", encoding="utf-8") as f:
    f.write("\n".join(class_names))
print(f"✅ Labels: {labels_path}")

# กราฟ Accuracy
plt.figure(figsize=(10, 4))
acc  = history1.history["accuracy"]  + history2.history["accuracy"]
val  = history1.history["val_accuracy"] + history2.history["val_accuracy"]
plt.plot(acc, label="Train Accuracy")
plt.plot(val, label="Val Accuracy")
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_OUTPUT, "accuracy_plot.png"))
plt.show()
print("\n🎉 เสร็จสมบูรณ์!")