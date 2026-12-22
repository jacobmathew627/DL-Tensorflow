import tensorflow as tf


def main():
    # Example binary-classification labels and predicted probabilities.
    y_true = tf.constant([0, 1, 1, 0, 1, 0, 1, 1], dtype=tf.int32)
    probabilities = tf.constant(
        [0.10, 0.85, 0.40, 0.30, 0.72, 0.65, 0.91, 0.55],
        dtype=tf.float32,
    )

    predictions = tf.cast(probabilities >= 0.5, dtype=tf.int32)

    metrics = [
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ]

    for metric in metrics:
        metric.update_state(y_true, probabilities)
        print(f"{metric.name}: {metric.result().numpy():.3f}")

    # Rows represent true labels; columns represent predicted labels.
    confusion = tf.math.confusion_matrix(
        y_true,
        predictions,
        num_classes=2,
    )
    print("\nConfusion matrix (true rows, predicted columns):")
    print(confusion.numpy())


if __name__ == "__main__":
    main()
