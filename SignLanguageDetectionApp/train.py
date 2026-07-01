import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from collections import Counter

# -----------------------------
# Load dataset
# -----------------------------
X = np.load("X_data.npy")
y = np.load("y_labels.npy")

print("Original dataset shape:", X.shape)

# -----------------------------
# Remove classes with very few samples
# -----------------------------
counter = Counter(y)

valid_classes = [cls for cls, count in counter.items() if count >= 5]

mask = np.isin(y, valid_classes)

X = X[mask]
y = y[mask]

print("Filtered dataset shape:", X.shape)

# -----------------------------
# Re-map labels to continuous values
# -----------------------------
unique_labels = np.unique(y)

label_map = {label: idx for idx, label in enumerate(unique_labels)}

y = np.array([label_map[label] for label in y])

num_classes = len(unique_labels)

print("Number of classes:", num_classes)

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# One-hot encoding
# -----------------------------
y_train = tf.keras.utils.to_categorical(y_train, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)

# -----------------------------
# Model architecture
# -----------------------------
model = models.Sequential([

    layers.Input(shape=(63,)),

    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),

    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),

    layers.Dense(64, activation='relu'),

    layers.Dense(num_classes, activation='softmax')
])

# -----------------------------
# Compile model
# -----------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    verbose=1
)

# -----------------------------
# Train model
# -----------------------------
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=150,
    batch_size=32,
    callbacks=[early_stop, reduce_lr]
)

# -----------------------------
# Evaluate model
# -----------------------------
test_loss, test_acc = model.evaluate(X_test, y_test)

print("Test Accuracy:", test_acc)

# -----------------------------
# Save model
# -----------------------------
model.save("isl_landmark_model.h5")

print("Model training completed.")