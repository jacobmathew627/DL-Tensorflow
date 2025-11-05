import tensorflow as tf

x = tf.range(1,17,dtype = tf.float32)

x = tf.reshape(x,(1,4,4,1))

f = tf.constant([1,-1,0,1],dtype=tf.float32)

f= tf.reshape(f,(2,2,1,1))

y = tf.nn.conv2d(x,f,strides=1,padding='VALID')

tf.print('OUTPUT : ',y)

tf.print('Shape : ',y.shape)


x = tf.range(1,17,dtype= tf.float32)

x = tf.reshape(x,(1,4,4,1))

f = tf.constant([1,-1,0,1],dtype = tf.float32)

f = tf.reshape(f,(2,2,1,1))

y = tf.nn.conv2d(x,f,strides=2,padding='SAME')

tf.print('OUTPUT : ',y)
tf.print('Shape : ',tf.shape(y))