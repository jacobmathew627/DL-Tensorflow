import tensorflow as tf
tf.random.set_seed(0)

x =tf.random.uniform((100,1),0,10)

y = 3 * x + 2 + tf.random.normal((100,1),stddev=0.3)

W = tf.Variable([[0.0]])
b=tf.Variable(0.0)

optimizer = tf.keras.optimizers.SGD(learning_rate = 0.01)

batch_size = 16
epochs = 5

for epoch in range(epochs):
    idx = tf.random.shuffle(tf.range(len(x)))

    for i in range(0,len(x),batch_size):
        batch_idx = idx[i : i + batch_size]
        xb = tf.gather(x,batch_idx)
        yb=tf.gather(y,batch_idx)
        
        with tf.GradientTape() as tape:
            y_pred = tf.matmul(xb,W) + b
            loss = tf.reduce_mean(tf.square(yb - y_pred))

        dW,db= tape.gradient(loss,[W,b])
        optimizer.apply_gradients(zip((dW,db),[W,b]))
        tf.print("Epoch", epoch, "| loss:", loss, "| W:", W, "| b:", b)
    