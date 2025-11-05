import tensorflow as tf

#same numbers ,different order

sentence1  = tf.constant([1,2,3]) #I love cats
sentence2  = tf.constant([3,2,1]) #Cats love I

tf.print("Sentence 1 :",sentence1)
tf.print("Sentence 2 : ",sentence2)

tf.print("Same tokens different ORDER -> meaning changes")

x = tf.constant([[0.2,0.5],[0.1,0.7],[0.3,0.4]])

dense = tf.keras.layers.Dense(1,use_bias = True)

out = dense(x)

tf.print("Dense output no time memory : ",out)

#Manual RNN logic


Wx = tf.constant(0.5) #Weight of current input
Wh = tf.constant(0.3) #Weight of previous hidden state

b = tf.constant(0.1) #Bias
h_prev= tf.constant(0.0) #Initial hidden state

x_seq = tf.constant([0.2,0.1,0.3])

for t in range(x_seq.shape[0]):
    x_t = x_seq[t]
    #New Hidden State h_t = tanh(Weight of current input * x_t + Weight of previous hidden state *Initial hidden state + bias)
    h_t = tf.tanh(Wx * x_t + Wh * h_prev + b)
    tf.print("Step :",t+1," : x=",x_t,",h_prev=",h_prev,"->h_t=",h_t)

    h_prev = h_t


rnn = tf.keras.layers.SimpleRNN(units=1,return_sequences = True , return_state=True)

x_tf = tf.reshape(x_seq,(1,3,1)) #batch size,timesteps,features

out_seq ,final_state = rnn(x_tf)

tf.print("Outputs at each timestep : ",out_seq)
tf.print("Final hidden state : ",final_state)

x = tf.reshape(tf.range(5,dtype=tf.float32),(1,5,1))
y=tf.constant([5.0])

model = tf.keras.Sequential([
    tf.keras.layers.SimpleRNN(8,activation = 'tanh',),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam',loss='mse')
model.fit(x,y,epochs=500,verbose=0)

pred = model(x)

tf.print("Predicted Value : ",pred[0,0])

x_seq = tf.constant([0.2,0.1,0.3])

x_tf = tf.reshape(x_seq,(1,3,1))

rnn = tf.keras.layers.SimpleRNN(units=1,return_sequences=True,return_state=True)

out_seq,last = rnn(x_tf)

tf.print("out_seq : ",out_seq)

tf.print("last_state : ",last)

tf.print("Shape->out_seq : ",out_seq.shape,"| last: ",last.shape)

x_tf = tf.reshape(x_seq,(1,3,1))
rnn = tf.keras.layers.SimpleRNN(units=3,return_sequences=True,return_state = True)

out_seq,last= rnn(x_tf)

tf.print("Each step hidden state (3 units ): ",out_seq)

tf.print("Final hidden state : ",last)

x_batch = tf.constant([[0.1,0.2,0.3],[0.4,0.5,0.6]])

x_batch = tf.reshape(x_batch,(2,3,1))

rnn = tf.keras.layers.SimpleRNN(units=2,return_sequences = True,return_state = True)

out_seq,last = rnn(x_batch)

tf.print("Output sequence shape : ",out_seq.shape)
tf.print("Last hidden state shape  : ",last.shape)