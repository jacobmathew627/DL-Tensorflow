import tensorflow as tf

x = tf.constant([[1,2,3],[4,5,6]],dtype = tf.float32)

bn = tf.keras.layers.BatchNormalization()

out = bn(x,training = True)

tf.print("Input : ",x)
tf.print("After Batch Normalization : ",out)

x = tf.constant([[1,2,3],[4,5,6],[7,8,9]])

bn =tf.keras.layers.BatchNormalization()

out = bn(x,training=True)

tf.print("Input : ",x)
tf.print("Output after Batch Normalization : ",out)
tf.print("Mean of BN output : ",tf.reduce_mean(out))
tf.print("Variance of BN output : ",tf.math.reduce_variance(out))

x = tf.random.normal((4,3),mean=100,stddev=50)

bn =tf.keras.layers.BatchNormalization()

out = bn(x,training = True)

tf.print('Raw Mean , Var : ',tf.reduce_mean(x),tf.math.reduce_variance(x))

tf.print("BN mean , var : ",tf.reduce_mean(out),tf.math.reduce_variance(out))

x = tf.constant([[1,2,3],[4,5,6]],dtype= tf.float32)

bn = tf.keras.layers.BatchNormalization()

out = bn(x,training = True)

tf.print("Output after BN : ",out)
tf.print("Gamma (scale ) : ",bn.gamma)
tf.print("Beta (shift ) : ",bn.beta)

x = tf.random.normal((3,3))
bn = tf.keras.layers.BatchNormalization()

out_train = bn(x,training=True)
out_infer = bn(x,training =False)

tf.print("Training Mode : ",out_train)
tf.print("Inference Mode : ",out_infer)

x=tf.random.normal((2,3))

bn_first = tf.keras.Sequential([
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
])

relu_first = tf.keras.Sequential([
    tf.keras.layers.ReLU(),
    tf.keras.layers.BatchNormalization(),
])

out1 = bn_first(x,training = True)
out2= relu_first(x,training =True)

tf.print("Out 1 : ",out1)
tf.print("Out 2 : ",out2)

x = tf.random.normal((1,8,8,3))

conv_bn = tf.keras.Sequential([
    tf.keras.layers.Conv2D(4,3,padding='same',use_bias=False),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
])

out = conv_bn(x,training=True)

tf.print('Input Shape : ',tf.shape(x))
tf.print("Output shape after conv-BN : ",tf.shape(out))

import matplotlib.pyplot as plt

x = tf.random.normal((100,3),mean = 50.0,stddev=20.0,dtype = tf.float32) 

bn = tf.keras.layers.BatchNormalization()

out = bn(x,training=True)

plt.subplot(1,2,1)
plt.title("Before BN ")
plt.hist(tf.reshape(x,[-1]).numpy(),bins=30,color='red')
plt.subplot(1,2,2)
plt.title("After BN")
plt.hist(tf.reshape(out,[-1]).numpy(),bins=30,color='green')
plt.show()