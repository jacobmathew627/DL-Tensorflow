import tensorflow as tf

x=tf.constant([[1],[2],[3],[4]],dtype= tf.float32)

y = 3 * x  + 2

model = tf.keras.Sequential([tf.keras.Input(shape=(1,)),tf.keras.layers.Dense(1)])

model.compile(optimizer = 'sgd',loss='mse')
model.fit(x,y,epochs = 100,verbose=0)

tf.print("Prediction : ",model.predict(tf.constant([[5.0]])))


x = tf.constant ([[1],[2],[3],[4],[5]],dtype = tf.float32)

y = 4 * x + 1

model =tf.keras.Sequential([tf.keras.Input(shape = (1,)),tf.keras.layers.Dense(1)])

model.compile(optimizer = 'sgd',loss = 'mse')

model.fit(x,y,epochs = 200,verbose = 0.0)

tf.print(model.predict(tf.constant([[6.0]])))

x = tf.constant([[1],[2],[3],[4],[5]],dtype = tf.float32)
y_pred = 5 * x - 3

model = tf.keras.Sequential([tf.keras.Input(shape = (1,)),tf.keras.layers.Dense(1)])

model.compile(optimizer = 'sgd',loss = 'mse')

model.fit(x,y,epochs=200,verbose=0.0)

tf.print("Predicted Value : ",model.predict(tf.constant([[6.0]])))

x = tf.constant([[1],[2],[3],[4],[5]],dtype = tf.float32)

noise = tf.random.normal(shape = x.shape,stddev = 3.0)

y_true = 3 * x  + 2 + noise

model = tf.keras.Sequential([tf.keras.Input(shape= (1,)),tf.keras.layers.Dense(1)])
model.compile(optimizer= 'sgd',loss= 'mse')

model.fit(x,y_true,epochs = 200,verbose =0.0)

tf.print("Predicted VAlue : ",model.predict(tf.constant([[6.0]])))