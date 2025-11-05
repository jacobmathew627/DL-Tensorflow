import tensorflow as tf

a =tf.Variable([1,2,3])

tf.print(a)
#You can update the values of a tensor using assign function

a.assign([4,5,6])
tf.print("Updated a : ",a)

a[1:3].assign([7,8])
tf.print("Updated a after slicing : ",a)

a.assign_add([1,1,1])
tf.print("a after assign_add : ",a)

a.assign_sub([2,2,2])
tf.print("a after assign_sub : ",a)

#All zero tensor 

zeros= tf.zeros([2,3])
tf.print("All zero tensor : ",zeros)

# all ones tensor

all_ones = tf.ones([3,4])
tf.print("All ones tensor : ",all_ones)

#custom fill or constant value tensor
constant = tf.fill([2,3],9)
tf.print("Constant tensor : ",constant)

#random uniform tensor
random_uniform = tf.random.uniform([2,3],minval=0,maxval=10,dtype=tf.int32)
tf.print("Random Uniform Tensor : ",random_uniform)

#random normal tensor
random_normal = tf.random.normal([2,3],mean=0,stddev = 1)
tf.print("Random Normal Tensor : ",random_normal)

#random seeding

tf.random.set_seed(42)
s1 = tf.random.uniform([2,2],minval = 0,maxval = 10,dtype= tf.int32)
s2 = tf.random.uniform([2,2],minval = 0,maxval = 1000,dtype = tf.int32)

tf.print(s1)
tf.print(s2)

s1_normal = tf.random.normal([2,2],mean = 0,stddev = 1)
s2_normal = tf.random.normal([2,2],mean = 0 ,stddev = 1)

tf.print(s1_normal)
tf.print(s2_normal)

# identity tensor

tensor1 = tf.constant([[1,2,3],[4,5,6]])
tensor_identity = tf.identity(tensor1)

tf.print('Original Tensor :',tensor1)
tf.print('Identity Tensor :',tensor_identity)