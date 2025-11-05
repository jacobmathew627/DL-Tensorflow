import tensorflow as tf
x = tf.Variable(2.0)
w = tf.Variable(3.0)

with tf.GradientTape() as tape:
    y = w * x + tf.square(x)
grads = tape.gradient(y,[w,x])
tf.print("dy/dw : ",grads[0])
tf.print("dy/dx :",grads[1])

x = tf.Variable(2.0)
w = tf.Variable(3.0)
b = tf.Variable(4.0)

with tf.GradientTape() as tape:
    y = w * x + tf.square(x) + b

grads = tape.gradient(y,[x,w,b])
tf.print("dy/dx : ",grads[0])
tf.print("dy/dw : ",grads[1])
tf.print("dy/db : ",grads[2])

x = tf.Variable(2.0)
w = tf.Variable(3.0)
z = tf.Variable(4.0)

with tf.GradientTape() as tape:
    y = w*x

grad =tape.gradient(y,[x,w,z])
tf.print("dy/dx : ",grad[0])
tf.print("dy/dw : ",grad[1])
tf.print("dy/dz : ",grad[2])