import tensorflow as tf

x = tf.reshape(tf.range(1,17,dtype = tf.float32),(1,4,4,1))

filter1 = tf.reshape(tf.constant([1,0,0,1],dtype = tf.float32),(2,2,1,1))

filter2 = tf.concat([filter1,-filter1],axis = -1)

y = tf.nn.conv2d(x,filter2,strides=1,padding='VALID')

tf.print('Output : ',y)
tf.print('Shape : ',tf.shape(y))


x_rgb = tf.random.uniform((1,4,4,3))

filters_rgb = tf.random.normal((2,2,3,2))

y_rgb = tf.nn.conv2d(x_rgb,filters_rgb,strides=1,padding='VALID')

tf.print('Output : ',y_rgb)
tf.print('Shape : ',tf.shape(y_rgb))


tf.print("Feature Map 1 : ",y_rgb[0:,:,:0])
tf.print("Feature Map 2 : ",y_rgb[0:,:,:1])

y_relu = tf.nn.relu(y_rgb)

tf.print("After relu activation : ",y_relu)

y_pool = tf.nn.max_pool2d(y_relu,ksize=2,strides=1,padding='VALID')
tf.print("After max pooling : ",y_pool)
tf.print("Shape after max pooling : ",tf.shape(y_pool))

#average pooling

y_avgpool =tf.nn.avg_pool2d(y_relu,ksize=2,strides=2,padding='VALID')

tf.print("After average pooling : ",y_avgpool)
tf.print("Shape : ",tf.shape(y_avgpool))

y_flat = tf.reshape(y_pool,(1,-1))

tf.print("Flattened Output : ",y_flat)

W = tf.random.normal((tf.shape(y_flat)[1],4))
b= tf.random.normal((4,))


#This is for hidden layer ig
dense_out =tf.matmul(y_flat,W) + b

tf.print("Dense Layer Output : ",dense_out)
tf.print("Dense Output Shape :  ",tf.shape(dense_out))

dense_relu = tf.nn.relu(dense_out)

#Next is the output layer
W_out= tf.random.normal((4,3))
b_out = tf.random.normal((3,))
logits= tf.matmul(dense_relu,W_out) + b_out

softmax_out = tf.nn.softmax(logits)

tf.print('Final Softmax Probabilities : ',softmax_out)
tf.print('Predicted Class : ',tf.argmax(softmax_out,axis = 1))