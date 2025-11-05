import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

(xtr,ytr) , (xte,yte) = tf.keras.datasets.cifar10.load_data()

print("xtr : ",xtr.shape)
print("xte : ",xte.shape)
print("ytr : ",ytr.shape)
print("yte : ",yte.shape)

xtr = xtr.astype("float32")/255.0
ytr= ytr.astype("float32")/255.0

sample =xtr[0:1]

data_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

aug_once = data_aug(sample,training=True)

print("aug shape : ",aug_once.shape)

plt.imshow(aug_once[0])

plt.axis('off')

plt.show()

conv_block = tf.keras.Sequential([
    tf.keras.Conv2D(32,3,padding='same',use_bias=False,input_shape=(32,32,3)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
])

out = conv_block(sample,training=False)

print("After Conv - BN - ReLU : ",out.shape)

pool_block = tf.keras.Sequential([
    tf.keras.layers.MaxPooling2D(pool_size=2,strides=2)
])

po=pool_block(out)

print("after max pool : ",po.shape)

mini_backbone = tf.keras.Sequential([
    data_aug,

    tf.keras.layers.Conv2D(32,3,padding='same',use_bias=False),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.Dropout(0.25),

    tf.keras.layers.Conv2D(64,3,padding='same',use_bias=False),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.Dropout(0.25),
    ])

tmp = mini_backbone(sample,training=True)

print("backbone out : ",tmp.shape)

head = tf.keras.Sequential([
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128,use_bias=False),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10,activation = 'softmax'),
])

logits = head(tmp,training=True)


print("Probs shape : ",logits.shape,"sum ",tf.reduce_sum(logits,axis=1).numpy())