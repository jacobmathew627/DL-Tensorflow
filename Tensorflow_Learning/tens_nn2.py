import tensorflow as tf

x  = tf.constant([[1,2,3],[4,5,6]],dtype =  tf.float32)

W = tf.Variable([[0.1,0.2,0.3],[0.4,0.5,0.6],[0.7,0.8,0.9]])

b = tf.Variable([[0.5,0.2,0.3]])

z = tf.matmul(x,W)+b

a = tf.nn.tanh(z)

tf.print("z =", z)
tf.print("a =", a)
tf.print("Shapes:", x.shape, W.shape, b.shape, a.shape)

x  = tf.constant([[1,2,3],[4,5,6]],dtype =  tf.float32)

y = 2 * x + 1

model = tf.keras.Sequential([tf.keras.Input(shape=(3,)),tf.keras.layers.Dense(3)])

out = model(x)
dense_layer = model.layers[-1]        # last layer (Dense)
tf.print("Output:\n", out)
tf.print("Weight shape:", dense_layer.kernel.shape)
tf.print("Bias shape:", dense_layer.bias.shape)
tf.print("Output shape:", out.shape)
model.compile(optimizer='sgd',loss='mse')
model.fit(x,y,epochs=200,verbose=0.0)
new_input = tf.constant([[7,8,9]],dtype = tf.float32)


prediction= model(new_input)

tf.print("Prediction for new input : ",prediction)
