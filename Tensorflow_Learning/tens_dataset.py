import tensorflow as tf

x = tf.constant([1,2,3,4,5])
y = x * 2

dataset =tf.data.Dataset.from_tensor_slices((x,y))
for a,b in dataset:
    tf.print("x : ",a ," | y : ",b )

x = tf.constant([10,20,30,40,50])
y = x *2

dataset = tf.data.Dataset.from_tensor_slices((x,y)).batch(2)
for a,b in dataset:
    tf.print("Batch x : ",a, "| Batch y : ",b)

x = tf.constant([100,200,300,400,500])
y = x *2

dataset = tf.data.Dataset.from_tensor_slices((x,y)).batch(3)
for a,b in dataset:
    tf.print("Batch x : ",a, "| Batch y : ",b)

#Shuffle

x = tf.constant([1,2,3,4,5])
y = x * 2

dataset = tf.data.Dataset.from_tensor_slices((x,y)).shuffle(2)
for a, b in dataset:
    tf.print(a,b)

x = tf.random.normal(shape=(100,1),mean = 5.0 ,stddev = 2.0 ,dtype = tf.float32)

noise = tf.random.normal(shape=(100,1),mean = 0.0 ,stddev = 0.5)

y = 3 * x + 2 + noise 

print("-------------------------")

tf.print("Example x : ",x[:5])
tf.print("Example b : ",y[:5])

dataset = (tf.data.Dataset.from_tensor_slices((x,y)).shuffle(100).batch(10).repeat(2))
for batch_x,batch_y in dataset.take(3) : 
    tf.print("Batch x : ",batch_x,"| batch_y : ",batch_y)

x = tf.range(1,11,dtype = tf.float32)

y = 2* x + 1

x = tf.reshape(x,(-1,1))
y = tf.reshape(y,(-1,1))

dataset  = tf.data.Dataset.from_tensor_slices((x,y)).shuffle(10).batch(2)

for a,b in dataset : 
    tf.print("x : ",a," | y : ",b)
    tf.print("Batch Shape :", tf.shape(a))

x = tf.random.uniform((20,1),minval = 1,maxval= 20)
noise = tf.random.normal((20,1),stddev=0.3)

y = 4 * x + 1 + noise

dataset = (tf.data.Dataset.from_tensor_slices((x,y)).shuffle(20).batch(4).repeat(2))

for step,(a,b) in enumerate(dataset.take(3)):
     tf.print("Step:", step, "| x:", a, "| y:", b)




