import tensorflow as tf

(xtr,ytr),  (xte,yte) = tf.keras.datasets.mnist.load_data()

xtr = xtr[...,None]/255.0
xte = xte[...,None]/255.0

i = tf.keras.Input(shape= (28,28,1))

x = tf.keras.layers.Conv2D(8,kernel_size =3,padding = 'same',use_bias = False)(i)

x = tf.keras.layers.BatchNormalization()(x)

x = tf.keras.layers.ReLU()(x)

x = tf.keras.layers.MaxPool2D()(x)

x = tf.keras.layers.Flatten()(x)

o = tf.keras.layers.Dense(10,activation = 'softmax')(x)

model = tf.keras.Model(inputs=i,outputs=o)

model.compile(optimizer = 'adam',loss= 'sparse_categorical_crossentropy',metrics = ['accuracy'])

model.fit(xtr,ytr,validation_data=(xte,yte),epochs = 2 , batch_size = 128 , verbose = 1)

model.predict(xte[:3])

