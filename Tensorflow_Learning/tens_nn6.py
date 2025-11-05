import tensorflow as tf

import matplotlib.pyplot as plt

import numpy as np 

x = np.linspace(-5,5,50).reshape(-1,1)

y = 2 * np.square(x) + 3 * x + 1

x  = x/10.0

model = tf.keras.Sequential([tf.keras.Input(shape=(1,)),tf.keras.layers.Dense(32,activation = 'tanh'),tf.keras.layers.Dense(16,activation = 'tanh'),tf.keras.layers.Dense(1)])

model.compile(optimizer='adam',loss = 'mse')

history = model.fit(x,y,epochs= 500,validation_split = 0.2 ,verbose = 0.0)

plt.plot(history.history['loss'],label = "Training Loss")

plt.plot(history.history['val_loss'],label = "Validation Loss")

plt.xlabel("Epochs")
plt.ylabel("MSE Loss")

plt.title("Learning Curves")

plt.legend()
plt.show()

y_pred = model.predict(x)

# 2️⃣ Print a few sample comparisons
print("\nSample Predictions vs True Values:\n")
for i in range(0, len(x), 5):  # show every 5th point
    print(f"x={x[i][0]*10:.2f} | True y={y[i][0]:.2f} | Pred y={y_pred[i][0]:.2f} | Error={abs(y[i][0]-y_pred[i][0]):.2f}")

# 3️⃣ Visualize True vs Predicted
plt.scatter(x*10, y, color='blue', label='True (actual)')
plt.scatter(x*10, y_pred, color='red', label='Predicted (model)')
plt.title("True vs Predicted Values")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()

# 4️⃣ Visualize error magnitude
errors = np.abs(y - y_pred)
plt.bar(range(len(errors)), errors.flatten(), color='orange')
plt.title("Prediction Errors for Each Data Point")
plt.xlabel("Sample Index")
plt.ylabel("Absolute Error")
plt.show()

model.summary()