import tensorflow as tf

x= tf.constant([1,2,3],dtype  = tf.int32)
#tf.cast function
y =tf.cast(x,dtype= tf.float32)
tf.print('Before :',x)
tf.print('After :',y)

tf.print('x.type : ',x.dtype)
tf.print('y.type : ',y.dtype)

#tf.clip_by_value() function

a = tf.constant([-5,0,5,10,15])
clipped = tf.clip_by_value(a,0,10)
tf.print('Clipped Tensor : ',clipped)

b = tf.constant([[1,2],[3,4]])
padded= tf.pad(b,paddings = [[1,1],[2,2]])
tf.print(padded)

padded_5 = tf.pad(b,paddings = [[1,1],[2,2]],constant_values=5)
tf.print(padded_5)

padded_x = tf.pad(x,paddings=[[1,1]])
tf.print(padded_x)