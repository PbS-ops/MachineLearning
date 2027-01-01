import numpy as np
import math

S = 3
Dq = 2
Dk = 2
Dv = 3
Dx = 4
Di = 4 * Dx

def softmax(x, axis=None):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

X = np.array([[0.312, 0.395, -1.343, 2.102],
       [1.232, 2.567, -0.123, 0.838],
       [2.134, -3.123, 0.123, -0.271]])
Wq = np.random.rand(Dx, Dq)
Wk = np.random.rand(Dx, Dk)
Wv = np.random.rand(Dx, Dv)

W1 = np.random.randn(Dx, Di) * 0.01
b1 = np.zeros(Di)
W2 = np.random.randn(Di, Dx) * 0.01
b2 = np.zeros(Dx)

def self_attention(X):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    
    A = Q @ K.T / math.sqrt(Dk)
    AA = softmax(A, axis=1)
    O = AA @ V
    return O

def causal_attention(query, key, value):
    d_k = query.shape[1]
    seq_len = query.shape[0]
    
    mask = np.triu(np.ones((seq_len, seq_len)), k=1)
    mask = np.where(mask == 0, 0.0, -1e9)
    
    attn = query @ key.T / math.sqrt(d_k)
    masked_attn = attn + mask
    attention_weights = softmax(masked_attn, axis=-1)
    output = attention_weights @ value
    
    return output

def FFN(x):
    x_flat = x.reshape(-1, x.shape[-1])
    h = np.maximum(0, x_flat @ W1 + b1)
    output_flat = h @ W2 + b2
    output = output_flat.reshape(x.shape)
    return output