import tensorflow as tf

x = tf.constant([[1,2,3],[4,5,6]])

print("Original Tensor : ",x)
print("Shape : ",x.shape)

y = tf.reshape(x,[3,2])
print("\nReshaped Tensor :",y)
print("Shape : ",y.shape)

#Flattening the tensor  
z = tf.reshape(x,[-1])
print("\nReshaped Tensor with -1 :",z)
print("Shape :",z.shape)

a = tf.constant([1,2,3])

print("Original a :",a)
print("Shape:",a.shape)
b = tf.reshape(a,[1,3])

print("Reshaped a :",b)
print("Shape:",b.shape)

c =tf.reshape(a,[3,1])
print("c :",c)
print("Shape:",c.shape)

d = tf.reshape(a,[-1,1])
print("d :",d)
print("Shape:",d.shape)

tf.print(a)

tensor_1d = tf.constant([1,2,3])
tf.print("1D Tensor :",tensor_1d)
tf.print("Rank of 1D Tensor :",tf.rank(tensor_1d))
tf.print("Shape of 1D Tensor :",tf.shape(tensor_1d))

tensor_2d = tf.constant([[1,2,3]])
tf.print("\n2D Tensor :",tensor_2d)
tf.print("Rank of 2D Tensor :",tf.rank(tensor_2d))
tf.print("Shape of 2D Tensor :",tf.shape(tensor_2d))


tensor_1d_reshaped = tf.reshape(tensor_1d,[1,3])
tf.print("\nReshaped 1D Tensor to 2D Tensor :",tensor_1d_reshaped)
tf.print("Rank of Reshaped Tensor :",tf.rank(tensor_1d_reshaped))
tf.print("Shape of Reshaped Tensor :",tf.shape(tensor_1d_reshaped))

# reshaping to 3d tensor
tensor_3d = tf.reshape(tensor_1d,[1,1,3])
#batch ,row,column
tf.print("\nReshaped 1D Tensor to 3D Tensor :",tensor_3d)
tf.print("Rank of 3D Tensor :",tf.rank(tensor_3d))
tf.print("Shape of 3D Tensor :",tf.shape(tensor_3d))

#zero dimensional tensor
tensor_0d =tf.constant(5)
tf.print("\n0D Tensor :",tensor_0d)
tf.print("Rank of 0D Tensor :",tf.rank(tensor_0d))
tf.print("Shape of 0D Tensor :",tf.shape(tensor_0d))

#reshaping 0d tensor to 1d tensor
tensor_0d_reshaped = tf.reshape(tensor_0d,[1])
tf.print("\nReshaped 0D Tensor to 1D Tensor :",tensor_0d_reshaped)

#reshaping 0d tensor to 2d tensor
tensor_0d_reshaped_2d = tf.reshape(tensor_0d,[1,1])
tf.print("\nReshaped 0D Tensor to 2D Tensor :",tensor_0d_reshaped_2d)
