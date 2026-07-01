import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# =========================
# Dataset path
# =========================
dataset_path = r"E:\2025-2026\Indian sign Language-Real-life Words\Indian sign Language-Real-life Words\New folder\train"

# =========================
# Parameters
# =========================
img_height = 200
img_width = 200
batch_size = 16   # CPU friendly
epochs = 20

# =========================
# Data Generator
# =========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,

    # Augmentation
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    brightness_range=[0.7,1.3],
    horizontal_flip=True
)

train_gen = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_gen = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# =========================
# Save class order
# =========================
class_indices = train_gen.class_indices
print("Classes found:", class_indices)

with open("class_indices.json","w") as f:
    json.dump(class_indices,f)

num_classes = len(class_indices)

# =========================
# Load EfficientNetB0
# =========================
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(img_height,img_width,3)
)

# Fine tuning
base_model.trainable = True

for layer in base_model.layers[:-40]:
    layer.trainable = False


# =========================
# Build model
# =========================
model = models.Sequential([

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.BatchNormalization(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(num_classes, activation="softmax")

])

# =========================
# Compile model
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# Early stopping
# =========================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# =========================
# Train
# =========================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs,
    callbacks=[early_stop]
)

# =========================
# Save model
# =========================
model.save("sign_language_efficientnet_cpu.h5")

print("Training completed")