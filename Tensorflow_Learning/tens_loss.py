import tensorflow as tf
y_true = tf.constant([[3.0],[5.0],[7.0]])
y_pred1 = tf.constant([[2.0],[5.1],[6.9]])
y_pred2 = tf.constant([[1.0],[4.0],[10.0]])

mse = tf.keras.losses.MeanSquaredError()
tf.print("Low MSE : ",mse(y_true,y_pred1))
tf.print("High MSE : ",mse(y_true,y_pred2))

#Binary Cross Entropy

y_true =tf.constant([[1.0],[0.0],[1.0]])
y_pred_good = tf.constant([[0.9],[0.1],[0.6]])
y_pred_bad = tf.constant([[0.4],[0.6],[0.4]])

bce = tf.keras.losses.BinaryCrossentropy()
tf.print("Good Prediction  BCE : ",bce(y_true,y_pred_good))
tf.print("Bad Prediction BCE : ",bce(y_true,y_pred_bad))

x= tf.random.uniform((20,1),0,10)
y_true = 3 * x + 2
W = tf.Variable([[0.0]])
b=tf.Variable(0.0)

optimizer = tf.keras.optimizers.Adam(learning_rate = 0.1)
mse = tf.keras.losses.MeanSquaredError()
for step in range(100):
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W) +b
        loss = mse(y_true,y_pred)
    grads=tape.gradient(loss,[W,b])
    optimizer.apply_gradients(zip(grads,[W,b]))
    tf.print("Step:",step,"Loss:",loss,"W:",W,"b:",b)