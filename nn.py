import numpy as np


class NeuralNetwork:
    epsilon = 1e-7

    def __init__(self, *layer_sizes):
        self.layer_sizes = layer_sizes
        self.weights = []
        self.biases = []

        for in_size, out_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.weights.append(np.random.randn(in_size, out_size) * np.sqrt(2. / in_size))
            self.biases.append(np.zeros(out_size))

    def forward(self, batch):
        a = batch
        z = []
        h = [batch]
        for W, B in zip(self.weights[:-1], self.biases[:-1]):
            pre_activation = a @ W + B
            z.append(pre_activation)

            a = np.maximum(0, pre_activation)
            h.append(a)

        logits = a @ self.weights[-1] + self.biases[-1]
        return h, logits

    def softmax(self, logits):
        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        sum_probs = np.sum(probs, axis=1, keepdims=True)

        return probs / sum_probs

    def inference(self, batch):
        h, logits = self.forward(batch)
        return h, self.softmax(logits)

    def softmax_differentiation(self, batch):
        batch_size = batch.shape[0]
        h, y_hat = self.inference(batch)
        jacobians = np.zeros((batch_size, y_hat.shape[1], y_hat.shape[1]))
        for i, sample_y_hat in enumerate(y_hat):
            jacobian = -np.outer(sample_y_hat, sample_y_hat)
            diagonal = np.squeeze(sample_y_hat * (1 - sample_y_hat))
            np.fill_diagonal(jacobian, diagonal)
            jacobians[i] = jacobian

        return jacobians

    def backpropogation(self, learning_rate, x_train, y_train):
        batch_size = x_train.shape[0]
        h, y_hat = self.inference(x_train)
        error = y_hat - y_train
        jacobians = self.softmax_differentiation(x_train)

        CEL_partial = np.sign(error)
        first_partial = CEL_partial / np.maximum(1 - np.abs(error), self.epsilon)
        delta = (first_partial[:, None, :] @ jacobians).squeeze(axis=1)
        for H, W, B in zip(reversed(h), reversed(self.weights), reversed(self.biases)):
            bias_partial = np.mean(delta, axis=0)
            weight_partial = (H.T @ delta) / batch_size

            relu_deriv = H > 0
            delta = relu_deriv * (delta @ W.T)

            W -= learning_rate * weight_partial
            B -= learning_rate * bias_partial

    def split_batches(self, batch_size, x_train, y_train):
        indices = np.random.permutation(x_train.shape[0])
        x_shuffled = x_train[indices]
        y_shuffled = y_train[indices]
        batches_train = []
        batches_output = []

        for start_idx in np.arange(0, len(x_shuffled), batch_size):
            end_idx = start_idx + batch_size
            batches_train.append(x_shuffled[start_idx:end_idx])
            batches_output.append(y_shuffled[start_idx:end_idx])

        return batches_train, batches_output

    def train(self, epochs, learning_rate, batch_size, x_train, y_train):
        loss_history = []
        for epoch in range(epochs):

            batches_train, batches_output = self.split_batches(batch_size, x_train, y_train)
            for batch_train, batch_output in zip(batches_train, batches_output):
                self.backpropogation(learning_rate, batch_train, batch_output)

            _, y_hat = self.inference(x_train)
            error = y_hat - y_train
            loss = np.sum(-np.log(np.maximum(1 - np.abs(error), self.epsilon))) / x_train.shape[0]
            loss_history.append(loss)

        return loss_history

    def save_model(self, filename):
        np.savez(
            filename,
            architecture=self.layer_sizes,
            **{f"W{i}" : W for i, W in enumerate(self.weights)},
            **{f"B{i}" : B for i, B in enumerate(self.biases)},

        )