import tensorflow as tf

def generate_data(n=10):
    x = tf.random.uniform((n,1),0,10)
    y = 3*x + 2
    return x,y

x,y_true = generate_data(20)

W = tf.Variable([[0.0]])
b = tf.Variable(0.0)

optimizer1= tf.keras.optimizers.SGD(learning_rate = 0.01)
'''
for step in range(2000):
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W) + b
        loss = tf.reduce_mean(tf.square(y_true - y_pred))
    grads = tape.gradient(loss,[W,b])
    optimizer.apply_gradients(zip(grads,[W,b]))
    tf.print("Step", step, "Loss", loss, "W", W, "b", b)

'''

for step in range(5):
    with  tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W) + b
        loss = tf.reduce_mean(tf.square(y_true - y_pred))
    grads = tape.gradient(loss,[W,b])
    optimizer1.apply_gradients(zip(grads,[W,b]))
    tf.print("Step", step, "Loss", loss, "W", W, "b", b)

optimizer2 = tf.keras.optimizers.RMSprop(learning_rate = 0.05)
for step in range(5):
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W) + b
        loss = tf.reduce_mean(tf.square(y_true - y_pred ))
    grads = tape.gradient(loss,[W,b])
    optimizer2.apply_gradients(zip(grads,[W,b]))
    tf.print("Step", step, "Loss", loss, "W", W, "b", b)

optimizer3 = tf.keras.optimizers.Adagrad(learning_rate = 0.1)

for step in range(5):
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W) + b
        loss = tf.reduce_mean(tf.square(y_true - y_pred))
    grads = tape.gradient(loss,[W,b])
    optimizer3.apply_gradients(zip(grads,[W,b]))
    tf.print("Step", step, "Loss", loss, "W", W, "b", b)


optimizer4 = tf.keras.optimizers.Adamax(learning_rate = 0.1)

for step in range(5):
    with tf.GradientTape() as tape:
        y_pred= tf.matmul(x,W) + b
        loss = tf.reduce_mean(tf.square(y_true - y_pred))
    grads= tape.gradient(loss,[W,b])
    optimizer4.apply_gradients(zip(grads,[W,b]))
    tf.print("Step", step, "Loss", loss, "W", W, "b", b)

optimizer5 = tf.keras.optimizers.Adam(learning_rate= 0.1)

for step in range(5):
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W) +b
        loss = tf.reduce_mean(tf.square(y_true - y_pred))
    grads = tape.gradient(loss,[W,b])
    optimizer5.apply_gradients(zip(grads,[W,b]))
    tf.print("Step", step, "Loss", loss, "W", W, "b", b)