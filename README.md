# Deep Learning with TensorFlow

A hands-on learning repository documenting practical work with **Deep Learning, neural networks, TensorFlow, and Keras**.

The repository contains small experiments and implementations covering tensor operations, model building, training, evaluation, and neural-network architectures.

## Repository Structure

```text
DL-Tensorflow/
├── Tensorflow_Learning/
│   ├── tens_metrics.py       # Classification metrics and confusion matrix
│   ├── tens_callbacks.py     # Early stopping in a regression example
│   └── ...                   # Tensor, gradient, model, CNN and data examples
└── Tensorflow_Experiments/
    └── ...                   # CIFAR-10, IMDB and model experiments
```

## Learning Examples

| File | Concept |
|---|---|
| `Tensorflow_Learning/tens_metrics.py` | Binary accuracy, precision, recall, and confusion matrix |
| `Tensorflow_Learning/tens_callbacks.py` | Training callbacks and early stopping with restored best weights |
| `Tensorflow_Learning/tens_minibatchgd.py` | Mini-batch gradient descent with `GradientTape` |
| `Tensorflow_Learning/tens_dropout.py` | Dropout behavior during training and inference |
| `Tensorflow_Experiments/cifar10.py` | CNN image classification using CIFAR-10 |
| `Tensorflow_Experiments/comp_imdb.py` | LSTM and GRU sentiment-model comparison |

## Technologies

- Python
- TensorFlow and Keras
- NumPy
- Matplotlib
- Jupyter Notebook

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/jacobmathew627/DL-Tensorflow.git
cd DL-Tensorflow
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

**Windows PowerShell**
```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install tensorflow numpy matplotlib pandas jupyter
```

### 4. Run an example

From the repository root:

```bash
python Tensorflow_Learning/tens_metrics.py
python Tensorflow_Learning/tens_callbacks.py
```

Some experiments download datasets through Keras when first executed, so an internet connection may be required.

## Learning Approach

The repository follows a practical, experiment-driven approach:

1. Understand a concept.
2. Implement it with TensorFlow.
3. Run the example and inspect the output.
4. Experiment with model or training settings.
5. Record observations and improve the implementation.

## Author

**Jacob Mathew**

B.Tech — Computer Science and Engineering (Artificial Intelligence)

[GitHub](https://github.com/jacobmathew627)
