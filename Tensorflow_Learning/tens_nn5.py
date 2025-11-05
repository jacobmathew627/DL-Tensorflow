import tensorflow as tf

import numpy as np

from sklearn.model_selection import train_test_split

x = np.linspace(-5,5,50).reshape(-1,1)

y = 2 *np.square(x) + 3 * x + 1

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

x_train,x_test = x_train / 10.0 , x_test/10.0

model = tf.keras.Sequential([tf.keras.Input(shape = (1,)),tf.keras.layers.Dense(64,activation = 'relu'),tf.keras.layers.Dense(32,activation = 'relu'),tf.keras.layers.Dense(1)])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate = 0.05),loss = 'mse',metrics = ['mae'])

history = model.fit(x_train,y_train,epochs = 500,verbose = 0)

test_loss , test_mae = model.evaluate(x_test,y_test,verbose = 0)

tf.print("\n✅ Test MSE:", test_loss)
tf.print("✅ Test MAE:", test_mae)

import matplotlib.pyplot as plt

y_pred = model.predict(x_test)

plt.scatter(x_test * 10 , y_test , color = 'blue',label = 'True')
plt.scatter(x_test *10 , y_pred , color = 'red', label = 'True')

plt.xlabel("x")
plt.ylabel("y")
plt.title("True vs Predicted")
plt.legend()
plt.show()