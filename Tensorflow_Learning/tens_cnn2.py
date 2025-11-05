import tensorflow as tf

(xtr,ytr) ,(xte,yte) = tf.keras.datasets.mnist.load_data()

xtr = xtr.astype("float32")[...,None]/255.0

xte = xte.astype("float32")[...,None]/255.0

i = tf.keras.Input(shape= (28,28,1))

x=tf.keras.layers.Conv2D(8,3,padding='same',activation='relu')(i)

x = tf.keras.layers.MaxPool2D()(x)

x = tf.keras.layers.Conv2D(16,3,padding= 'same',activation='relu')(x)

x = tf.keras.layers.Conv2D(16,3,padding='same',activation='relu')(x)

x = tf.keras.layers.Flatten()(x)

o = tf.keras.layers.Dense(10,activation="softmax")(x)

model = tf.keras.Model(inputs=i,outputs=o)

model.compile(optimizer ="adam",loss="sparse_categorical_crossentropy",metrics=['accuracy'])

model.summary()
model.fit(xtr,ytr,epochs=50,batch_size = 128,validation_data=(xte,yte))