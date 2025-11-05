#Neural Network Practice

import tensorflow as tf

x = tf.constant([[1,2,3]],dtype= tf.float32)

W = tf.Variable([[0.2],[0.4],[0.6]])

b=tf.Variable([0.5])

z = tf.matmul(x,W) + b

relu = tf.nn.relu(z)

tf.print("z1 : ",z)
tf.print("relu: ",relu)

#Neural Network Practice 2

x = tf.constant([[1,2,3]],dtype= tf.float32)

W = tf.Variable([[0.1,0.2],[0.3,0.4],[0.5,0.6]])

b=tf.Variable([0.5,0.2])

z = tf.matmul(x,W) + b

relu = tf.nn.relu(z)
tf.print("z2 : ",z)
tf.print("relu: ",relu)

#Batch  Input Neural Network

x = tf.constant([[1,2,3],[4,5,6]],dtype = tf.float32)

W = tf.Variable([[0.2,0.4],[0.4,0.3],[0.6,0.5]])

b = tf.Variable([0.5,0.2])

z = tf.matmul(x,W) + b

tf.print("Output : ",z)
tf.print("Shapes : ",x.shape,W.shape,b.shape,z.shape)

#Neural Network using Dense Layer

x = tf.constant([[1,2,3],[4,5,6]],dtype=tf.float32)

#dense =tf.keras.layers.Dense(2,activation = 'relu',input_shape = (3,))
dense =tf.keras.Sequential([tf.keras.Input(shape = (3,)),tf.keras.layers.Dense(2,activation = 'relu')])

out = dense(x)

dense_layer = dense.layers[-1]

tf.print("Output : ",out)
tf.print("Weight shape : ",dense_layer.kernel.shape)
tf.print("Bias shape  : ",dense_layer.bias.shape)