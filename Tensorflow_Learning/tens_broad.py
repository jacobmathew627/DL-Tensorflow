import tensorflow as tf
x = tf.constant([[1,2,3],[4,5,6]])
y = tf.constant([1,2,3])

broadcast_sum  = x + y

print('Broadcasted Sum :',broadcast_sum)

broadcast_mult = x * y 
print('Broadcasted Multiplication :',broadcast_mult)


a = tf.constant([[[1],[2],[3]],[[4],[5],[6]]])
tf.print(a)
tf.print(tf.shape(a))

b = tf.constant([10,20,30])
tf.print(b)
tf.print(tf.shape(b))
print('-----')
tf.print('a+b = ',a+b)  

tensor1 = tf.constant([[1,2,3],[4,5,6]])
tensor2= tf.constant([1,2,3])
tf.print("tensor 1 shape : ",tf.shape(tensor1))
tf.print("tensor 2 shape : ",tf.shape(tensor2))
tf.print('tensor1 + tensor2 :',tensor1 + tensor2)

#Scalar Broadcasting

tensor3 = tf.constant([[1,2,3],[4,5,6]])
tensor4 = tf.constant(5)

tf.print('Scalar Broadcasting result : ', tensor3 + tensor4)