import tensorflow as tf

x = tf.constant([[1,2,3],[4,5,6]],dtype = tf.float32)

drop = tf.keras.layers.Dropout(0.5)

y_train = drop(x,training = True)

y_test = drop(x,training=False)

tf.print('Input : ',x)
tf.print('After Dropout (training = True) : ',y_train)
tf.print('After Dropout (training = False ) : ',y_test)

x = tf.constant([[10.0,10.0,10.0,10.0]])

drop = tf.keras.layers.Dropout(0.5)

y =drop(x,training=True)

tf.print("Input sum : ",tf.reduce_sum(x))

tf.print("Output sum : ",tf.reduce_sum(y))

