# ---------------------------------------------------------------
# 🧩 CIFAR-10 Image Classification using Weight Initialization and Regularization
# ---------------------------------------------------------------

import tensorflow as tf
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# STEP 1: Load CIFAR-10 Dataset
# ---------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize pixel values (0–255 → 0–1)
x_train = tf.cast(x_train, tf.float32) / 255.0
x_test  = tf.cast(x_test, tf.float32) / 255.0

# Flatten label shape
y_train = tf.squeeze(y_train)
y_test  = tf.squeeze(y_test)

# Class names for reference
class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

print("Train shape:", x_train.shape)
print("Test shape:", x_test.shape)

# ---------------------------------------------------------------
# STEP 2: Define CNN Model with Weight Initialization + Regularization
# ---------------------------------------------------------------
# He Normal initialization → best for ReLU activations
initializer = tf.keras.initializers.HeNormal()

# L2 Regularization → penalizes large weights
regularizer = tf.keras.regularizers.l2(0.001)

model = tf.keras.Sequential([
    # Conv Block 1
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same',
                           kernel_initializer=initializer,
                           kernel_regularizer=regularizer,
                           input_shape=(32,32,3)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same',
                           kernel_initializer=initializer,
                           kernel_regularizer=regularizer),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Dropout(0.25),

    # Conv Block 2
    tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same',
                           kernel_initializer=initializer,
                           kernel_regularizer=regularizer),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same',
                           kernel_initializer=initializer,
                           kernel_regularizer=regularizer),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Dropout(0.3),

    # Flatten + Dense
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu',
                          kernel_initializer=initializer,
                          kernel_regularizer=regularizer),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')
])

# ---------------------------------------------------------------
# STEP 3: Compile the Model
# ---------------------------------------------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ---------------------------------------------------------------
# STEP 4: Train the Model
# ---------------------------------------------------------------
history = model.fit(
    x_train, y_train,
    epochs=20,
    batch_size=128,
    validation_data=(x_test, y_test)
)

# ---------------------------------------------------------------
# STEP 5: Evaluate the Model
# ---------------------------------------------------------------
loss, acc = model.evaluate(x_test, y_test)
tf.print("\n✅ Test Accuracy:", acc)
tf.print("Test Loss:", loss)

# ---------------------------------------------------------------
# STEP 6: Plot Accuracy & Loss Curves
# ---------------------------------------------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title("Accuracy over Epochs")
plt.xlabel("Epochs"); plt.ylabel("Accuracy")
plt.legend(); plt.grid(True)

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Loss over Epochs")
plt.xlabel("Epochs"); plt.ylabel("Loss")
plt.legend(); plt.grid(True)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# STEP 7: Visualize Predictions
# ---------------------------------------------------------------
pred = model.predict(x_test[:10])
pred_classes = tf.argmax(pred, axis=1)

plt.figure(figsize=(10,3))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i])
    plt.title(f"P:{class_names[pred_classes[i]]}\nT:{class_names[y_test[i]]}")
    plt.axis('off')
plt.suptitle("CIFAR-10 Predictions vs Actual Labels", fontsize=14)
plt.show()

# ---------------------------------------------------------------
# ✅ END OF PROGRAM
# ---------------------------------------------------------------
