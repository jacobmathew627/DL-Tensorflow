import tensorflow as tf


def main():
    tf.random.set_seed(42)

    # Create a small synthetic regression dataset: y is approximately 3x + 2.
    x = tf.reshape(tf.linspace(-1.0, 1.0, 256), (-1, 1))
    noise = tf.random.normal(shape=tf.shape(x), stddev=0.1)
    y = 3.0 * x + 2.0 + noise

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(1,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    history = model.fit(
        x,
        y,
        validation_split=0.2,
        epochs=100,
        callbacks=[early_stopping],
        verbose=0,
    )

    best_epoch = min(
        range(len(history.history["val_loss"])),
        key=history.history["val_loss"].__getitem__,
    ) + 1

    print(f"Training stopped after {len(history.epoch)} epoch(s).")
    print(f"Best validation loss was at epoch {best_epoch}.")
    print(f"Final recorded validation loss: {history.history['val_loss'][-1]:.4f}")


if __name__ == "__main__":
    main()
