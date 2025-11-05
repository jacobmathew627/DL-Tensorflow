import tensorflow as tf

x = tf.random.uniform((100,1),0,10)

y = 3 * x + 2

dataset = (tf.data.Dataset.from_tensor_slices((x,y)).map(lambda x ,y : (x/10.0 , y )).shuffle(100).batch(10).prefetch(tf.data.AUTOTUNE))

for batch_x,batch_y in dataset.take(2):
    tf.print("Batch x:", batch_x)