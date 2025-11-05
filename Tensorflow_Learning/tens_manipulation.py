import tensorflow as tf
import numpy as np

matrix1 = np.array([(2,2,2),(2,2,2),(2,2,2)],dtype = 'int32')
matrix2 = np.array([(1,1,1),(1,1,1),(1,1,1)],dtype  = 'int32')
print(matrix1)
print(matrix2)

matrix1 = tf.constant(matrix1)
matrix2 =tf.constant(matrix2)

matrix_product = tf.matmul(matrix1,matrix2)
print('Matrix Product :',matrix_product)

matrix_sum = tf.add(matrix1,matrix2)
print('Matrix Sum :',matrix_sum)

#Rank of matrix ig
print('Rank:',tf.rank(matrix1))
#Shape of matrix
print('Shape:',tf.shape(matrix1))