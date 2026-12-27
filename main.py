import gzip
import numpy as np
from nn import NeuralNetwork
import matplotlib.pyplot as plt

with gzip.open("train-images-idx3-ubyte.gz", "rb") as f:
    images = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 784) / 255.0

with gzip.open("train-labels-idx1-ubyte.gz", "rb") as f:
    labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)

with gzip.open("t10k-images-idx3-ubyte.gz", "rb") as f:
    test_images = np.frombuffer(
        f.read(), dtype=np.uint8, offset=16
    ).reshape(-1, 784) / 255.0

with gzip.open("t10k-labels-idx1-ubyte.gz", "rb") as f:
    test_labels = np.frombuffer(
        f.read(), dtype=np.uint8, offset=8
    )

encoded = np.zeros((len(labels), 10))
encoded[np.arange(len(labels)), labels] = 1
labels = encoded

epochs = 50
batch_size = 64
learning_rate = 0.01
n_samples = images.shape[0]

nn = NeuralNetwork(784, 256, 128, 64, 10)

loss_history = nn.train(epochs, learning_rate, batch_size, images, labels)

plt.plot(range(1, len(loss_history) + 1), loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")

_, predictions = nn.inference(test_images)
predicted_digits = np.argmax(predictions, axis=1)
accuracy = np.round(np.mean(predicted_digits == test_labels) * 100, 2)

print(f"Test accuracy: {accuracy}%")

nn.save_model(f"mnist_model_{accuracy}")

plt.show()

