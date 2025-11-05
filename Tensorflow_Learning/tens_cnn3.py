import tensorflow as tf

x = tf.range(1,26,dtype = tf.float32)

tf.print('1 D tensor : ',x)
tf.print('1 D tensor shape : ',tf.shape(x))

x_2d = tf.reshape(x,(5,5)) #Reshape to 2D
tf.print('2 D tensor : ',x_2d)
tf.print('2 D tensor shape : ',tf.shape(x_2d))

x_3d = tf.expand_dims(x_2d,axis=-1) #Add Channel Dimension
tf.print('3 D tensor : ',x_3d)
tf.print('3 D tensor shape : ',tf.shape(x_3d))


x_4d = tf.expand_dims(x_3d,axis=0) #Add Batch Dimension
tf.print('4 D tensor : ',x_4d)
tf.print('4 D tensor shape : ',tf.shape(x_4d))

#Shortcut trick x = tf.reshape(tf.range(1,26,dtype = tf.float32),(1,5,5,1))

conv = tf.keras.layers.Conv2D(filters=1,kernel_size =3,padding='valid',use_bias=False)

conv.build(x_4d.shape)

kernel_1d = tf.constant([1,0,1,0,1,0,1,0,0],dtype=tf.float32)

kernel_2d = tf.reshape(kernel_1d,(3,3))

kernel_3d =tf.expand_dims(kernel_2d,axis=-1)

kernel_4d = tf.expand_dims(kernel_3d,axis=-1) 

#kernel 4d tensor (height,width,input,output)

conv.set_weights([kernel_4d])

y = conv(x_4d)

tf.print("Output Feature Map :",y)

#Apply activation function onto feature map

y_relu = tf.nn.relu(y)

tf.print("After relu : ",y_relu)

#Max Pooling done here

y_pool = tf.nn.max_pool2d(y_relu,ksize= 2,strides=1,padding='VALID')

tf.print('After Max Pooling : ',y_pool)

tf.print('Shape after pooling : ',tf.shape(y_pool))

#Flattening the layer

flat = tf.reshape(y_pool,(1,-1))

dense = tf.keras.layers.Dense(1)

output = dense(flat)

tf.print("Final Output : ",output)

