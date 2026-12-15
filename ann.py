
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_d(x):
    return x * (1 - x)

# XOR dataset
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

# Random weights and biases (2 inputs -> 4 hidden -> 1 output)
np.random.seed(1)
wh = np.random.uniform(size=(2, 4))
bh = np.random.uniform(size=(1, 4))
wo = np.random.uniform(size=(4, 1))
bo = np.random.uniform(size=(1, 1))

lr = 0.5

for epoch in range(10000):
    # Forward pass
    h_out = sigmoid(np.dot(X, wh) + bh)
    out = sigmoid(np.dot(h_out, wo) + bo)

    # Backpropagation
    error = y - out
    d_out = error * sigmoid_d(out)
    d_hid = np.dot(d_out, wo.T) * sigmoid_d(h_out)

    # Update weights and biases
    wo = wo + np.dot(h_out.T, d_out) * lr
    bo = bo + np.sum(d_out, axis=0, keepdims=True) * lr
    wh = wh + np.dot(X.T, d_hid) * lr
    bh = bh + np.sum(d_hid, axis=0, keepdims=True) * lr

    if epoch % 2000 == 0:
        loss = np.mean(error ** 2)
        print("Epoch:", epoch, "Loss:", round(loss, 5))

print("Final Output:\n", out)