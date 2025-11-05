import tensorflow as tf
import numpy as np
x = tf.Variable(3.0)

with tf.GradientTape() as tape:
    y = x**2 + 2*x + 1

dy_dx = tape.gradient(y,x)
tf.print("dy/dx : ",dy_dx)

# next qn

x = tf.Variable(2.0)

with tf.GradientTape() as tape:
     y = 3*x**3 + 2*x**2+x+10
dy_dx = tape.gradient(y,x)
tf.print('dy/dx :',dy_dx)

x = tf.Variable(1.0)

with tf.GradientTape() as tape:
     y = tf.sin(x) + tf.cos(x) + tf.exp(x)

dy_dx = tape.gradient(y,x)
tf.print('dy/dx :',dy_dx)


x = tf.Variable(2.0)
with tf.GradientTape() as tape:
     y = (x**2 + 3*x + 1)**2
dy_dx = tape.gradient(y,x)
tf.print('dy/dx : ',dy_dx)

x = tf.Variable(1.5)
with tf.GradientTape() as tape:
     y = tf.square(x) + tf.pow(x,3) + tf.exp(x)
dy_dx = tape.gradient(y,x)
tf.print("dy/dx : ",dy_dx)

x = tf.Variable(2.0)
with tf.GradientTape() as tape :
     y = 1/x + x**(-2)
dy_dx = tape.gradient(y,x)
tf.print("dy/dx : ",dy_dx)

x = tf.Variable(2.0)
with tf.GradientTape() as tape:
     y = tf.math.log(x) + tf.abs(x)
dy_dx = tape.gradient(y,x)
tf.print("dy/dx : ",dy_dx)

for val in np.linspace(-3,3,7):
    x = tf.Variable(val)
    with tf.GradientTape() as tape:
        y = x ** 2
    dy_dx = tape.gradient(y, x)
    tf.print("x =", x, "dy/dx :", dy_dx)

