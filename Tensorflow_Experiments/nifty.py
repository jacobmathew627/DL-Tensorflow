import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

data = pd.read_csv("NIFTY50.csv")
print(data.head())
print("Columns : ",data.columns)

data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
data = data.dropna(subset=['Close'])

close_data = data['Close'].values.reshape(-1,1)
scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(close_data)

print("Scaled Shape : ",scaled_data.shape)

def create_dataset(dataset,time_step = 60):
    X,y = [],[]
    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:i+time_step,0])
        y.append(dataset[i+time_step,0])
    return np.array(X),np.array(y)

X,y = create_dataset(scaled_data,60)

split  = int(0.8 * len(X))

X_train,X_test = X[:split],X[split:]
y_train,y_test=y[:split],y[split:]

X_train = X_train[...,None]
X_test = X_test[...,None]

model = tf.keras.Sequential([
    tf.keras.layers.LSTM(50,return_sequences = True,input_shape= (60,1)),
    tf.keras.layers.LSTM(50,return_sequences = False),
    tf.keras.layers.Dense(25,activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer = 'adam',loss='mse')
model.summary()

history = model.fit(X_train,y_train,epochs = 20,batch_size = 32,validation_data = (X_test,y_test))

train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

train_predict = scaler.inverse_transform(train_predict)
test_predict = scaler.inverse_transform(test_predict)

y_train_actual = scaler.inverse_transform(y_train.reshape(-1,1))

y_test_actual = scaler.inverse_transform(y_test.reshape(-1,1))

# Combine predictions for full visualization and predict next day

train_len = len(train_predict)
test_len  = len(test_predict)

plt.figure(figsize=(10,6))
plt.plot(y_train_actual, label='Train Actual', color='blue')
plt.plot(range(train_len, train_len+test_len), y_test_actual, label='Test Actual', color='green')
plt.plot(range(train_len, train_len+test_len), test_predict, label='Predicted', color='red')
plt.title("NIFTY-50 Price Prediction (LSTM)")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.show()

# Predict the next day
last_60_days = scaled_data[-60:]   # last 60 days from full dataset
X_input = np.reshape(last_60_days, (1, 60, 1))
predicted_price = model.predict(X_input)
predicted_price = scaler.inverse_transform(predicted_price)
print("📈 Predicted Next Day Close:", predicted_price[0][0])
