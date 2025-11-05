import tensorflow as tf

from keras.preprocessing.sequence import pad_sequences

from keras.datasets import imdb

import numpy as np

(x_train,y_train) , (x_test,y_test) = imdb.load_data(num_words = 10000)

print("Training Samples : ",len(x_train))

print("Sample review as (as integers : )",x_train[0][0:10])

#Padding the sequence for equal length

maxlen = 200
x_train  = pad_sequences(x_train,maxlen=maxlen)

x_test = pad_sequences(x_test,maxlen = maxlen)

tf.print("Padded Shape : ",tf.shape(x_train))


# Build the RNN Model 

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim = 10000,output_dim = 64,input_length = maxlen),
    tf.keras.layers.SimpleRNN(64,activation='tanh'),
    tf.keras.layers.Dense(1,activation='sigmoid')
])

model.compile(optimizer = 'adam',loss= 'binary_crossentropy',metrics = ['accuracy'])

history = model.fit(x_train,y_train,epochs = 5,batch_size = 128,validation_data = (x_test,y_test),verbose=1)

loss,acc = model.evaluate(x_test,y_test,verbose =1)

print('Test Accuracy :  ',acc)

sample =x_test[0:1]

pred = model.predict(sample)

print("Predicted Probability : ",pred[0][0])
print("Predicted Class : ","Positive " if pred[0][0] > 0.5 else "Negative")
print("Actual Label : ","Positive " if y_test[0] == 1 else "Negative")