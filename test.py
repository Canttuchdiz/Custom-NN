import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

x = rng.uniform(-2, 2, size=(50, 3))

x0, x1, x2 = x.T  # Each is one input column, with 50 values

y0 = 2 * np.tanh(x0 - 0.5 * x1) + 0.5 * np.tanh(x2)
y1 = np.tanh(x1 + x2) - np.tanh(x0 - x2)

y = np.column_stack((y0, y1))
y += rng.normal(0, 0.15, size=y.shape)

W1 = rng.uniform(-0.5, 0.5, size=(3, 4))  # 3 inputs → 4 hidden neurons
W2 = rng.uniform(-0.5, 0.5, size=(4, 2))  # 4 hidden neurons → 2 outputs

b1 = np.zeros(4)  # One bias per hidden neuron
b2 = np.zeros(2)  # One bias per output neuron

x_line = np.linspace(x.min(), x.max(), 200)
loss_history = []

for i in range(2000):
    h = np.maximum(0, x @ W1 + b1)
    y_hat = h @ W2 + b2
    error = y_hat - y
    loss_history.append(np.mean(error ** 2))
    alpha = 0.01
    relu_deriv = np.where(h != 0, 1, h)

    dl_db1 = np.mean((2 * (relu_deriv * (error @ W2.T))), axis=0)
    dl_dw1 = (2 * x.T @ (relu_deriv * (error @ W2.T)))/len(x)
    dl_dw2 = (2 * h.T @ error)/len(error)
    dl_db2 = np.mean(2 * error, axis=0)

    W1 -= alpha * dl_dw1
    b1 -= alpha * dl_db1
    W2 -= alpha * dl_dw2
    b2 -= alpha * dl_db2

plt.figure()
plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Loss")

plt.figure()
plt.scatter(y[:, 0], y_hat[:, 0], color="red", label="Output 0")
plt.scatter(y[:, 1], y_hat[:, 1], color="blue", label="Output 1")
lims = [y.min(), y.max()]
plt.plot(lims, lims, "k--", label="Ideal fit (y_hat = y)")
plt.xlabel("Actual y (dataset)")
plt.ylabel("Predicted y_hat (model)")
plt.legend()
plt.show()


