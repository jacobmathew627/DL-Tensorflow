import tensorflow as tf

x = tf.constant([[1],[2],[3],[4]],dtype =tf.float32)

y = 3 * x + 2

model = tf.keras.Sequential([tf.keras.Input(shape=(1,)),tf.keras.layers.Dense(4,activation='relu'),tf.keras.layers.Dense(1)])

model.compile(optimizer = 'sgd',loss = 'mse')

model.fit(x,y,epochs = 100,verbose= 0.0)

tf.print("Prediction for x = 5 : ",model.predict(tf.constant([5.0])))
tf.print("Prediction for x = 5 : ",model(tf.constant([5.0])))

for layer in model.layers:
    tf.print(layer.name , " : ",[w.shape for w in layer.weights])