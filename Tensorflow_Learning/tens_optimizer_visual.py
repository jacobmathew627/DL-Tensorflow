import tensorflow as tf
import matplotlib.pyplot as plt

# === 1. Generate sample data ===
def generate_data(n=30):
    x = tf.random.uniform((n, 1), 0, 10)
    y = 3 * x + 2
    return x, y

x, y_true = generate_data(30)

# === 2. Define function to train model with given optimizer ===
def train_optimizer(optimizer, steps=200):
    # Initialize weights
    W = tf.Variable([[0.0]])
    b = tf.Variable(0.0)
    losses = []

    for step in range(steps):
        with tf.GradientTape() as tape:
            y_pred = tf.matmul(x, W) + b
            loss = tf.reduce_mean(tf.square(y_true - y_pred))
        grads = tape.gradient(loss, [W, b])
        optimizer.apply_gradients(zip(grads, [W, b]))
        losses.append(loss.numpy())
    return losses, W.numpy(), b.numpy()

# === 3. Define optimizers to compare ===
optimizers = {
    "SGD": tf.keras.optimizers.SGD(learning_rate=0.01),
    "RMSProp": tf.keras.optimizers.RMSprop(learning_rate=0.05),
    "Adagrad": tf.keras.optimizers.Adagrad(learning_rate=0.1),
    "Adamax": tf.keras.optimizers.Adamax(learning_rate=0.1),
    "Adam": tf.keras.optimizers.Adam(learning_rate=0.1)
}

# === 4. Train each optimizer and store results ===
results = {}
for name, opt in optimizers.items():
    print(f"\nTraining with {name}...")
    losses, W, b = train_optimizer(opt)
    results[name] = (losses, W, b)
    print(f"{name} Final W: {W}, b: {b}, Final Loss: {losses[-1]}")

# === 5. Plot loss curves ===
plt.figure(figsize=(10,6))
for name, (losses, _, _) in results.items():
    plt.plot(losses, label=name)
plt.title("Optimizer Convergence Comparison")
plt.xlabel("Training Steps")
plt.ylabel("Loss (MSE)")
plt.legend()
plt.grid(True)
plt.show()
