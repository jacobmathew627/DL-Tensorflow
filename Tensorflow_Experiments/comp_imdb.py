import time
import numpy as np

import tensorflow as tf

from keras.datasets import imdb
from keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt

(x_train,y_train),(x_test,y_test) = imdb.load_data(num_words  = 10000)

x_train = pad_sequences(x_train,maxlen = 200)

x_test = pad_sequences(x_test,maxlen = 200)

def build_lstm_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim = 10000,output_dim = 64,input_length = 200),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(1,activation = 'sigmoid'),
    ])

    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    return model

lstm_model = build_lstm_model()
lstm_model.summary()

start = time.time()
hist_lstm = lstm_model.fit(x_train,y_train,epochs = 5,batch_size = 128,validation_data = (x_test,y_test),verbose=1)

time_lstm = time.time() - start

loss_lstm,acc_lstm = lstm_model.evaluate(x_test,y_test,verbose = 0)

tf.print("Accuracy : ",acc_lstm)

def build_gru_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim = 10000,output_dim = 64,input_length = 200),
        tf.keras.layers.GRU(64),
        tf.keras.layers.Dense(1,activation = 'sigmoid'),
    ])
    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    return model

gru_model = build_gru_model()
gru_model.summary()

start = time.time()
hist_gru = gru_model.fit(x_train,y_train,epochs = 5,batch_size = 128,validation_data = (x_test,y_test),verbose=1)

time_gru = time.time() - start

loss_gru,acc_gru = gru_model.evaluate(x_test,y_test,verbose = 0)

tf.print("Accuracy : ",acc_gru)

#Visualization

plt.figure(figsize= (10,4))

plt.subplot(1,2,1)

plt.plot(hist_lstm.history['val_accuracy'],'b-o',label='LSTM Val Acc')

plt.plot(hist_gru.history['val_accuracy'],'r-o',label= 'GRU Val Acc')

plt.title("Validation Accuracy")

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

plt.subplot(1,2,2)

plt.plot(hist_lstm.history['val_loss'],'b-o',label='LSTM Val Loss')

plt.plot(hist_gru.history['val_loss'],'r-o',label= 'GRU Val Loss')

plt.title("Validation Loss")

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()
plt.show()