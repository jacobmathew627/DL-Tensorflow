import tensorflow as tf

#Zero Init

dense_zero = tf.keras.layers.Dense(2,input_shape=(3,),kernel_initializer = 'zeros',bias_initializer='zeros')
dense_zero.build((None,3))

w,b = dense_zero.weights

tf.print("Weight : ",w)

tf.print("Bias : ",b)

x =tf.constant([[1,2,3]],dtype =tf.float32)

y = dense_zero(x)
tf.print("Output : ",y)

dense_b = tf.keras.layers.Dense(2,input_shape=(3,),kernel_initializer='zeros')

bias_initializer = tf.keras.initializers.Constant(1.0)

dense_b.build((None,3))

x = tf.constant([[1,2,3]],dtype = tf.float32)

tf.print("Output : ",dense_b(x))

