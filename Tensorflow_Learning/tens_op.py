import tensorflow as tf

a = tf.constant([[1,2],[3,4]])
b = tf.constant([[5,6],[7,8]])

print('Addition : ',a+b)
print('Subtraction :',a-b)
print('Multiplication :',a*b)
print('Division :',a/b)


print('Rank of matrix a :',tf.rank(a))
print('Rank of matrix b :',tf.rank(b))

print('Shape of matrix a :',tf.shape(a))
print('Shape of matrix b:',tf.shape(b))

z = tf.constant([1.2,2.3,3.4],dtype = tf.float32)

print('z:',z)

int_tens = tf.constant([1,2,3,4],dtype = tf.int32)

print('int_tens:',int_tens)

float_tens  = tf.cast(int_tens,tf.float32)

int_z = tf.cast(z,tf.int32)

print('float_tens:',float_tens)
print('int_z:',int_z)

#Arithmetic operations

x1 = tf.constant([10,20,30,40])
x2 = tf.constant([1,2,3,4])

tf.print('x1 + x2 = ',tf.add(x1,x2))
tf.print('x1 - x2 = ',tf.subtract(x1,x2))
tf.print('x1 * x2 = ',tf.multiply(x1,x2))
tf.print('x1 / x2 = ',tf.divide(x1,x2))

#matrix operations

m1 = tf.constant([[1,2],[3,4]])
m2 = tf.constant([[5,6],[7,8]])
tf.print('Matrix Multiplication :',tf.matmul(m1,m2))
tf.print('Element-wise Multiplication :',tf.multiply(m1,m2))

#Transpose of a matrix
tf.print('Transpose of m1 :',tf.transpose(m1))
tf.print('Transpose of m2 :',tf.transpose(m2))

#Inverse of a matrix
m1 = tf.cast(m1,tf.float32)
m3 = tf.linalg.inv(m1)
tf.print('Inverse of m1 :',m3)

tf.print('m1 * Inverse of m1 :',tf.matmul(m1,m3))  #Should give identity matrix

#Reduce Operations

r1 = tf.constant([[1,2,3],[4,5,6]])

#reduce sum
tf.print('Reduced sum of r1 :',tf.reduce_sum(r1))  #sum of all elements
tf.print('Reduced sum of r1 along axis 0 :',tf.reduce_sum(r1,axis = 0)) #Sum of each column
tf.print("Reduced sum of r1 along axis 1 : ",tf.reduce_sum(r1,axis=1)) #Sum of each row

#reduce mean
tf.print('Reduced mean of r1 : ', tf.reduce_mean(r1)) #Mean of all elements
tf.print('Reduced mean of r1 along axis 0 : ', tf.reduce_mean(r1,axis=0)) #Mean of each column
tf.print('Reduced mean of r1 along axis 1 : ', tf.reduce_mean(r1,axis=1)) #Mean of each row

#reduce max , reduce min
tf.print('Reduced max of r1 : ', tf.reduce_max(r1)) #Max of all elements
tf.print('Reduced min of r1 : ', tf.reduce_min(r1)) #Min of all elements
tf.print('Reduced max of r1 along axis 0 : ', tf.reduce_max(r1,axis=0)) #Max of each column
tf.print('Reduced min of r1 along axis 1 : ', tf.reduce_min(r1,axis=1)) #Min of each row


#reduce operations for boolean tensors

bools = tf.constant([[True,False],[True,True]])
tf.print('All true ? :', tf.reduce_all(bools))
tf.print('Any true ? :', tf.reduce_any(bools))
tf.print('All true along axis 0 ? :' , tf.reduce_all(bools,axis=0))
tf.print('Any true along axis 1 ? :',tf.reduce_any(bools,axis =1))

# Root Mean Square

rm = tf.constant([1,2,3],dtype = tf.float32)
rms = tf.sqrt(tf.reduce_mean(tf.square(rm)))
tf.print(rm)
tf.print('Root Mean Square : ',rms)
