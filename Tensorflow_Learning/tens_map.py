import tensorflow as tf

x = tf.constant([[10.0],[20.0],[30.0],[40.0]])

y = 3 * x + 2

dataset = tf.data.Dataset.from_tensor_slices((x,y))

def normalize(x,y):
    x = x/40.0
    return x,y

dataset= dataset.map(normalize)

for features,labels in dataset:
    tf.print("x:", features, "| y:", labels)
    