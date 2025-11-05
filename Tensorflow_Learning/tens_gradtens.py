import tensorflow as tf

x = tf.Variable([1,2,3],dtype=tf.float32)
with tf.GradientTape() as tape: 
    y = tf.reduce_sum(tf.square(x)) #Summation of all squared values of each element in the matrix x
grad = tape.gradient(y,x)

tf.print("X : ",x)
tf.print("Gradient : ",grad)

w = tf.Variable(2.0)

with tf.GradientTape() as tape:
    loss = tf.square(w-4)

grad = tape.gradient(loss,w)
tf.print("Gradient : ",grad)

learning_rate = 0.1
w.assign_sub(learning_rate * grad)
tf.print("Updated w : ",w)

A = tf.Variable([[1,2],[3,4]],dtype = tf.float32)

with tf.GradientTape() as tape:
    y = tf.reduce_sum(tf.square(A))
grad =  tape.gradient(y,A)
tf.print("Gradient : ",grad)

x = tf.Variable(1.0)
with tf.GradientTape() as tape:
    y=  tf.sin(tf.square(x) + 1)

grad = tape.gradient(y,x)
tf.print("Gradient : ",grad)

x=tf.Variable([1,2,3],dtype = tf.float32)
with tf.GradientTape() as tape:
    y = tf.reduce_sum(tf.pow(x,3) + 2 * x)

grad =tape.gradient(y,x)
tf.print("Gradient : ",grad)

A = tf.Variable([[1,2],[3,4]],dtype = tf.float32)
with tf.GradientTape() as tape:
    y = tf.reduce_sum(tf.pow(A,3) + tf.pow(A,2))

grad = tape.gradient(y,x)
print("Gradient : ",grad)

x = tf.Variable(1.0)
with tf.GradientTape() as outer_tape:
    with tf.GradientTape() as inner_tape:
        y = tf.pow(x,4 ) + 2 * tf.square(x) + 3
    d1 = inner_tape.gradient(y,x)
d2 = outer_tape.gradient(d1,x)

tf.print("Second order gradient : ",d2)


#Mini Linear Model 
def generate_data(numsamples =10):
    x = tf.random.uniform(shape=(numsamples,1),minval = 0,maxval = 10,dtype = tf.float32)
    y = 3*x + 2
    return x,y
x,y_true = generate_data(10)

W = tf.Variable([[0.0]])
b= tf.Variable(0.0)
lr=0.01

for step in range(100) : 
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W) + b
        loss = tf.reduce_mean(tf.square(y_true - y_pred))
    grads = tape.gradient(loss,[W,b])
    W.assign_sub(grads[0]*lr)
    b.assign_sub(grads[1]*lr)
    tf.print("Step", step, "=> W:", W, "b:", b, "loss:", loss)