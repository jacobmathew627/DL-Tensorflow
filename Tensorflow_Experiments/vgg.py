# ----------------------------------------------------------
# 🧩 STEP 1: Import Libraries
# ----------------------------------------------------------
import tensorflow as tf
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# 🧩 STEP 2: Load MNIST Dataset
# ----------------------------------------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
print("Original shapes:", x_train.shape, y_train.shape)

# ----------------------------------------------------------
# 🧩 STEP 3: Preprocessing in Pure TensorFlow
# ----------------------------------------------------------
def preprocess(x, y):
    x = tf.image.resize(tf.image.grayscale_to_rgb(tf.expand_dims(x, -1)), [48, 48])
    x = tf.cast(x, tf.float32) / 255.0
    y = tf.one_hot(y, depth=10)
    return x, y

x_train, y_train = preprocess(x_train, y_train)
x_test, y_test   = preprocess(x_test, y_test)

print("After preprocessing:", x_train.shape, y_train.shape)

# ----------------------------------------------------------
# 🧩 STEP 4: Load Pretrained VGG19 (Feature Extractor)
# ----------------------------------------------------------
vgg = tf.keras.applications.VGG19(
    include_top=False,
    weights='imagenet',
    input_shape=(48, 48, 3)
)

# ----------------------------------------------------------
# 🧩 STEP 5: Freeze All VGG Layers (Feature Extraction Mode)
# ----------------------------------------------------------
for layer in vgg.layers:
    layer.trainable = False

# ----------------------------------------------------------
# 🧩 STEP 6: Build the New Model Using Functional API
# ----------------------------------------------------------
inputs = tf.keras.Input(shape=(48, 48, 3))
x = vgg(inputs, training=False)
x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(256, activation='relu')(x)
x = tf.keras.layers.Dropout(0.5)(x)
outputs = tf.keras.layers.Dense(10, activation='softmax')(x)
model = tf.keras.Model(inputs=inputs, outputs=outputs)

# ----------------------------------------------------------
# 🧩 STEP 7: Compile Model
# ----------------------------------------------------------
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# ----------------------------------------------------------
# 🧩 STEP 8: Train the Model
# ----------------------------------------------------------
history = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=5,
    batch_size=128
)

# ----------------------------------------------------------
# 🧩 STEP 9: Evaluate Performance
# ----------------------------------------------------------
loss, acc = model.evaluate(x_test, y_test)
tf.print("✅ Test Accuracy:", acc)

# ----------------------------------------------------------
# 🧩 STEP 10: Predict and Visualize Results
# ----------------------------------------------------------
preds = model(x_test[:10])
pred_classes = tf.argmax(preds, axis=1)
true_classes = tf.argmax(y_test[:10], axis=1)

plt.figure(figsize=(10, 3))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].numpy())
    plt.title(f"P:{pred_classes[i].numpy()} | T:{true_classes[i].numpy()}")
    plt.axis('off')
plt.suptitle("VGG19 MNIST Predictions", fontsize=14)
plt.show()

# ----------------------------------------------------------
# 🧩 STEP 11 (Optional): Fine-Tuning
# ----------------------------------------------------------
for layer in vgg.layers[-4:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(x_train, y_train, epochs=2, validation_data=(x_test, y_test))

# ----------------------------------------------------------
# ✅ END OF PROGRAM
# ----------------------------------------------------------
