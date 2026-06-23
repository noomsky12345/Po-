import tensorflow as tf
import numpy as np
from PIL import Image

MODEL_PATH = r"G:\GPA\rice_model\rice_model.tflite"
LABEL_PATH = r"G:\GPA\rice_model\labels.txt"
IMAGE_PATH = r"G:\GPA\test.jpg"  # เอารูปทดสอบไปไว้ตรงนี้ หรือแก้ path

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f.readlines()]

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

img = Image.open(IMAGE_PATH).convert("RGB")
img = img.resize((224, 224))
img = np.array(img, dtype=np.float32) / 255.0
img = np.expand_dims(img, axis=0)

interpreter.set_tensor(input_details[0]["index"], img)
interpreter.invoke()

pred = interpreter.get_tensor(output_details[0]["index"])[0]
idx = np.argmax(pred)

print("โรคที่ทำนาย:", labels[idx])
print("ความมั่นใจ:", round(float(pred[idx]) * 100, 2), "%")