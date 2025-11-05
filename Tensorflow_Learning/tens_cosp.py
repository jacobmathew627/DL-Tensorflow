import tensorflow as tf

a = tf.constant([[1,2],[3,4]])
b = tf.constant([[5,6]])

tf.print('Concatenated tensor : ', tf.concat([a,b],axis = 0))

c = tf.constant([[10,20],[30,40]])
d = tf.constant([[50,60],[70,80]])

tf.print('Concatenated tensor : ',tf.concat([c,d],axis = 1))

#Concatenation along last axis

x = tf.random.normal([1,4,4,8])
y = tf.random.normal([1,4,4,8])
#When axis is -1 then combine the features. the last parameter is for feature
result = tf.concat([x,y],axis = -1)

tf.print('Result : ',result)
tf.print('Shape after concat : ',tf.shape(result))

t1 = tf.constant([[1,2,3],[2,3,4]])
t2 = tf.constant([[5,6],[10,20]])

tf.print(tf.concat([t1,t2],axis = 1))

#adding column to a tensor

t3 = tf.constant([[1],[2]])

tf.print('tensor 1 t1 after adding column : ',tf.concat([t1,t3],axis = 1))

#tf.stack() function

tensor1 = tf.constant([1,2])
tensor2= tf.constant([3,4])
tensor3 = tf.constant([5,6])

stack0 = tf.stack([tensor1,tensor2,tensor3],axis = 0)
stack1 = tf.stack([tensor1,tensor2,tensor3], axis = 1)

tf.print("axis 0 stack  ", stack0)
tf.print("axis 0 stack shape : ",tf.shape(stack0))

tf.print("axis 1 stack : ", stack1)
tf.print("axis 1 shape : ",tf.shape(stack1))

#stacking 0D tensors

a = tf.constant(1)
b= tf.constant(2)
c = tf.constant(3)

res = tf.stack([a,b,c])

tf.print(res)