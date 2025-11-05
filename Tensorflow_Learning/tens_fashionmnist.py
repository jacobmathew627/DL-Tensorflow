import tensorflow as tf
import matplotlib.pyplot as plt
def load_fashion_mnist():
    (x_train,y_train) , (x_test,y_test) = tf.keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype('float32')/255.0
    x_test = x_test.astype('float32')/255.0

    x_train = x_train[...,None]
    x_test = x_test[...,None]

    class_names =["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]

    return (x_train,y_train) , (x_test,y_test) , class_names

(x_train,y_train) , (x_test,y_test ) ,class_names = load_fashion_mnist()

tf.print("Shape : ",x_train.shape)
tf.print("Class Names : ",class_names)

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32,3,activation='relu',padding='same',input_shape = (28,28,1)),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(64,3,activation='relu',padding='same'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dense(10,activation='softmax')
])

model.compile(optimizer = 'adam',loss='sparse_categorical_crossentropy',metrics= ['accuracy'])

history = model.fit(x_train,y_train,epochs=10,batch_size=128,validation_data=(x_test,y_test),verbose=1)

loss,acc = model.evaluate(x_test,y_test)

print(f'Test Accuracy :',acc)

pred = model.predict(x_test[:10])
pred_classes = tf.argmax(pred,axis= 1 ).numpy()
print("Actual : ",y_test[:10])

plt.figure(figsize=(12,4))

for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i].squeeze(),cmap='gray')
    color="green" if pred_classes[i] ==y_test[i] else "red"
    plt.title(f"P:{class_names[pred_classes[i]]}\n{class_names[y_test[i]]}",color=color,fontsize=9)
    plt.axis('off')

plt.suptitle('Fashion-MNIST Predictions vs Actual',fontsize=16)
plt.show()


model.summary()

