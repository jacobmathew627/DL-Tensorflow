import tensorflow as tf
import matplotlib.pyplot as plt
(x_train,y_train) , (x_test,y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train.astype('float32')/255.0
x_test = x_test.astype('float32')/255.0

x_train = x_train[...,None]
x_test = x_test[...,None]

model = tf.keras.Sequential([tf.keras.layers.Conv2D(8,3,activation='relu',input_shape=(28,28,1)),
                                    tf.keras.layers.MaxPooling2D(2),
                                    tf.keras.layers.Conv2D(16,3,activation='relu'),
                                    tf.keras.layers.MaxPooling2D(2),
                                    tf.keras.layers.Flatten(),
                                    tf.keras.layers.Dense(64,activation='relu'),
                                    tf.keras.layers.Dense(10,activation='softmax')
                                   ])

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
history = model.fit(x_train,y_train,epochs=5,batch_size = 128,validation_data = (x_test,y_test))

loss,acc = model.evaluate(x_test,y_test)
print("Test Accuracy : ",acc)

model.summary()

pred = model.predict(x_test[:10])

predicted_classes = tf.argmax(pred,axis=1).numpy()

plt.figure(figsize=(12,4))

for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i].squeeze(),cmap='gray')
    color ="green" if predicted_classes[i] == y_test[i] else "red"
    plt.title(f'Pred:{predicted_classes[i]}\nTrue : {y_test[i]}',color=color)
    plt.axis('off')

plt.suptitle('CNN Prediction vs Actual Labels',fontsize= 16)
plt.show()

