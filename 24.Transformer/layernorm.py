import numpy as np

S = 3
Dx = 4
eps = 1e-5

W_gamma = np.ones(Dx)
W_beta = np.zeros(Dx)

X = np.array([
    [0.312, 0.395, -1.343, 2.102],
    [1.232, 2.567, -0.123, 0.838],
    [2.134, -3.123, 0.123, -0.271]
])

def layer_norm(X):
    mean = np.mean(X, axis=-1, keepdims=True)
    std = np.std(X, axis=-1, keepdims=True)
    y = (X - mean) / (std + eps)
    output = W_gamma * y + W_beta
    return output

print(f"Layer Norm: {layer_norm(X)}")