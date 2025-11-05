import tensorflow as tf

x = tf.range(-5.0, 6.0, 1.0)
x = tf.reshape(x, (-1, 1))
y = 2 * tf.square(x) + 3 * x + 1

dataset = tf.data.Dataset.from_tensor_slices((x, y))
dataset = dataset.map(lambda x, y: (x / 10.0, y))
dataset = dataset.shuffle(20)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(20, activation='tanh'),
    tf.keras.layers.Dense(10, activation='tanh'),
    tf.keras.layers.Dense(1)
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.02)
model.compile(optimizer=optimizer, loss='mse')

model.fit(dataset, epochs=500, verbose=1.0)

tf.print("Prediction for x = 5 :", model(tf.constant([[5.0/10.0]])))

