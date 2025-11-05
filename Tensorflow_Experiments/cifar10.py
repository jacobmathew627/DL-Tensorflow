import tensorflow as tf
import matplotlib.pyplot as plt

(x_train,y_train),(x_test,y_test) = tf.keras.datasets.cifar10.load_data()

class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

tf.print("Training Data Shape : ",tf.shape(x_train))
tf.print("Testing Data Shape : ",tf.shape(x_test))

x_train = x_train.astype('float32')/255.0
x_test = x_test.astype('float32')/255.0

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32,3,activation='relu',padding='same',input_shape = (32,32,3)),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(64,3,activation='relu',padding='same'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(128,3,activation = 'relu',padding='same'),
    tf.keras.layers.MaxPooling2D(2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128,activation  ='relu'),
    tf.keras.layers.Dense(10,activation='softmax'),
])

model.summary()
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
history = model.fit(x_train,y_train,epochs=10,batch_size = 128,validation_data=(x_test,y_test))

loss,acc = model.evaluate(x_test,y_test)

tf.print(f'Test Accuracy : ',acc)

pred = model.predict(x_test[:10])
tf.print('Predicted : ',tf.argmax(pred,axis=1).numpy())
tf.print('Actual : ',y_test[:10].flatten())


predicted_classes= tf.argmax(pred,axis=1).numpy()

plt.figure(figsize=(12,4))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i])
    color='green' if predicted_classes[i]==y_test[i][0] else 'red'
    plt.title(f'P:{class_names[predicted_classes[i]]}\nT:{class_names[y_test[i][0]]}',color=color)
    plt.axis('off')
plt.show()