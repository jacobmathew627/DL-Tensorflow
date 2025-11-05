import tensorflow as tf

a = tf.constant([[5,10,15],[20,25,30],[35,40,45]])

tf.print(a[1,2])
tf.print(a[0,:])
tf.print(a[:,1])


b = tf.constant([10,20,30,40,50,60,70,80,90,100])

tf.print(b[1:5])
tf.print(b[::2])
tf.print(b[::-1])

#multidimensional slicing

m = tf.constant([[1,2,3,4],[5,6,7,8],[9,10,11,12]])
tf.print(m[0:2,1:3])
tf.print(m[:,::2])
tf.print(m[-2:,-2:])

x = tf.constant([[10,20,30],[40,50,60],[70,80,90]])
tf.print(x[0,:])
tf.print(x[:,1])
tf.print(x[-1,-1])

y = tf.constant([1,2,3,4,5,6,7,8,9,10])
tf.print(y[0:6:2])

#Negative Indexing

n1 = tf.constant([10,20,30,40,50,60,70,80])
tf.print(n1[-1])
tf.print(n1[-3])
tf.print(n1[-3:])

tf.print(n1[:-2])
tf.print(n1[-1::-2]) #This means start = -1 which is equal to length of tensor - 1 ,stop = default and step = -2 which means towards left aka reverse order skipping 2 elements at a time
tf.print(n1[-2::-2])
tf.print(n1[-2::2])
tf.print(n1[-7::2])

#ellipsis

e = tf.random.normal((32,64,64,3)) #4d tensor

tf.print('4D TENSOR:',e)
print('____________________________________________________________________________________________________________________')
#with ellipsis
tf.print(e[0,...])