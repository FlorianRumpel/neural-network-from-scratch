import numpy as np

hidden_Layers = 1
hidden_L_neurons = 128
output_neurons = 10
learning_rate = 0.05  # Slightly increased to help handle augmented data
training_batch_size = 50000
mini_batch_size = 100
epochs = 15  # Increased epochs to give the network more time to adjust
def augment_batch(X_batch):
    X_imgs = X_batch.reshape(-1, 28, 28).copy()

    for i in range(X_imgs.shape[0]):
        # 70% chance to apply a random spatial shift
        if np.random.rand() < 0.7:
            shift_x = np.random.randint(-2, 3)  # Choice of -2, -1, 0, 1, or 2
            shift_y = np.random.randint(-2, 3)

            # Shift horizontally
            X_imgs[i] = np.roll(X_imgs[i], shift_x, axis=1)
            if shift_x > 0:
                X_imgs[i, :, :shift_x] = 0
            elif shift_x < 0:
                X_imgs[i, :, shift_x:] = 0

            # Shift vertically
            X_imgs[i] = np.roll(X_imgs[i], shift_y, axis=0)
            if shift_y > 0:
                X_imgs[i, :shift_y, :] = 0
            elif shift_y < 0:
                X_imgs[i, shift_y:, :] = 0

    return X_imgs.reshape(-1, 784)

with open("train-images-idx3-ubyte", "rb") as f:
    images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)

with open("train-labels-idx1-ubyte", "rb") as f:
    labels = np.frombuffer(f.read(), np.uint8, offset=8)


def relu(x):
    return np.maximum(0.0, x)


def relu_derivative(x):
    return np.where(x > 0, 1, 0)


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


# Pure NumPy Data Augmentation: Randomly shifts images by -2 to +2 pixels


scaled_data = images[:training_batch_size] / 255.0

y_hat = np.zeros((training_batch_size, 10))
for i in range(training_batch_size):
    label = labels[i]
    y_hat[i][label] = 1

W1 = np.random.randn(784, hidden_L_neurons) * np.sqrt(2 / 784)
W2 = np.random.randn(hidden_L_neurons, 10) * np.sqrt(2 / hidden_L_neurons)
B1 = np.zeros((hidden_L_neurons))
B2 = np.zeros((10))

print("Training started with Data Augmentation...")

for epoch in range(epochs):
    indices = np.random.permutation(training_batch_size)
    X_shuffled = scaled_data[indices]
    Y_shuffled = y_hat[indices]

    epoch_loss = 0
    epoch_accuracy = 0
    num_batches = training_batch_size // mini_batch_size

    for i in range(0, training_batch_size, mini_batch_size):

        X_orig = X_shuffled[i : i + mini_batch_size]
        Y = Y_shuffled[i : i + mini_batch_size]

        # Apply the random shifts to this batch dynamically
        X = augment_batch(X_orig)

        # Forward pass
        Z1 = X @ W1 + B1
        A1 = relu(Z1)
        Z2 = A1 @ W2 + B2
        A2 = softmax(Z2)

        # Loss
        loss = -np.sum(Y * np.log(A2 + 1e-8)) / mini_batch_size
        epoch_loss += loss

        # Backward pass
        dA2 = (A2 - Y) / mini_batch_size

        dW2 = A1.T @ dA2
        dB2 = dA2.sum(axis=0)

        dA1 = dA2 @ W2.T
        dZ1 = dA1 * relu_derivative(Z1)

        dB1 = dZ1.sum(axis=0)
        dW1 = X.T @ dZ1

        # Update
        W1 -= learning_rate * dW1
        W2 -= learning_rate * dW2
        B1 -= learning_rate * dB1
        B2 -= learning_rate * dB2

        # Accuracy
        predictions = np.argmax(A2, axis=1)
        actual = np.argmax(Y, axis=1)
        batch_accuracy = np.mean(predictions == actual)
        epoch_accuracy += batch_accuracy

    total_loss = epoch_loss / num_batches
    total_acc = (epoch_accuracy / num_batches) * 100
    print(
        f"Epoch {epoch+1:02d}/{epochs:02d} | Loss: {total_loss:.4f} | Augmented Accuracy: {total_acc:.1f}%"
    )

np.savez("model.npz", W1=W1, W2=W2, B1=B1, B2=B2)
print("Model saved successfully as model.npz!")