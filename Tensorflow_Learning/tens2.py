#computation using tensorflow
import tensorflow as tf

a = tf.constant([[1,2],[3,4]],dtype=tf.float32)
b=tf.constant([[5,6],[7,8]],dtype=tf.float32)

add = tf.add(a,b)
sub = tf.subtract(a,b)
mul = tf.multiply(a,b) #Element wise multiplication
div = tf.divide(a,b)

tf.print("Add :",add)
tf.print("Subtract: ",sub)
tf.print("Multiply : ",mul)
tf.print("Divide :",div)

#Matrix Operations
#Here matrix multiplication is not equal to element wise multiplication

m1 = tf.constant([[1,2],[3,4]])
m2= tf.constant([[5,6],[7,8]])

tf.print("Matrix Multiplication : ",tf.matmul(m1,m2))
tf.print("Element wise multiplication : ",tf.multiply(m1,m2))

m = tf.constant([[1,2],[3,4]])
m = tf.cast(m,dtype = tf.float32)
tf.print("Transpose : ",tf.transpose(m))
tf.print("Determinant : ",tf.linalg.det(m))
tf.print("Inverse : ",tf.linalg.inv(m))

#reduction operation

tf.print("Mean :",tf.reduce_mean(m))
tf.print("Sum :",tf.reduce_sum(m))
tf.print("Max : ",tf.reduce_max(m))
tf.print("Sum per row : ",tf.reduce_sum(m,axis=1))
tf.print("Sum per column : ",tf.reduce_sum(m,axis=0))

#Math functions

x = tf.constant([-1.5,2.0,-3.7])
tf.print("Abs : ",tf.abs(x))
tf.print("Square : ",tf.square(x))
tf.print("Sqrt : ",tf.sqrt(tf.abs(x)))
tf.print("Exp : ",tf.exp(x))
tf.print("Log : ",tf.math.log(tf.abs(x)))
tf.print("Sin : ",tf.sin(x))
tf.print("Cos : ",tf.cos(x))

#Comparison and Logical Operations

tens1 = tf.constant([1,2,3])
tens2 = tf.constant([2,2,2])

tf.print("Equal : ",tf.equal(tens1,tens2))
tf.print("Greater : ",tf.greater(tens1,tens2))
tf.print("Less : ",tf.less(tens1,tens2))
tf.print("Where (tens1>tens2 ): ",tf.where(tens1 > tens2 ,tens1,tens2))

#Rounding Operations

r1 = tf.constant([1.2,2.7,-3.8])
tf.print("Round : ",tf.round(x))
tf.print("Floor : ",tf.floor(x))
tf.print("Ceil : ",tf.math.ceil(x))