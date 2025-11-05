import tensorflow as tf

x = tf.random.uniform((1,28,28,1))

model = tf.keras.Sequential([tf.keras.layers.Conv2D(4,3,activation = 'relu',input_shape= (28,28,1)),tf.keras.layers.MaxPooling2D(2),
                             tf.keras.layers.Conv2D(8,3,activation='relu'),tf.keras.layers.Flatten(),tf.keras.layers.Dense(16,activation='relu'),
                             tf.keras.layers.Dense(10,activation='softmax')])

out = model(x)

model.summary()

tf.print('Output : ',out)

predicted_class = tf.argmax(out,axis=1)

tf.print("Predicted Class : ",predicted_class)
tf.print("Input Shape : ",tf.shape(x))
tf.print("Output Shape : ",tf.shape(out))

