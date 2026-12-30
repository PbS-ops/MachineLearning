import numpy as np
from cnn_demo import ReluActivator, IdentityActivator, elementwise_op
from functools import reduce

def data_set():
    x = [np.array([[1], [2], [3]]), np.array([[4], [5], [6]])]
    d = np.array([[7], [8]])
    return x, d

class RecurrentLayer:
    def __init__(self, input_width, state_width, activator, learning_rate):
        self.input_width, self.state_width, self.activator, self.learning_rate = input_width, state_width, activator, learning_rate
        self.times = 0
        self.state_list = []
        self.state_list.append(np.zeros((state_width, 1)))
        self.U = np.random.uniform(-1e-4, 1e-4, (state_width, input_width))
        self.W = np.random.uniform(-1e-4, 1e-4, (state_width, state_width))
        
    def forward(self, input_array):
        self.times += 1
        state = np.dot(self.U, input_array) + np.dot(self.W, self.state_list[-1])
        elementwise_op(state, self.activator.forward)
        self.state_list.append(state)
    
    def backward(self, sensitivity_array, activator):
        self.calc_delta(sensitivity_array, activator)
        self.calc_gradient()
        
    def calc_delta(self, sensitivity_array, activator):
        self.delta_list = [np.zeros((self.state, 1)) for i in range(self.times)]
        self.delta_list.append(sensitivity_array)
        for k in range(self.times - 1, 0, -1): self.calc_delta_k(k, activator)
    
    def calc_delta_k(self, k, activator):
        state = self.state_list[k + 1].copy()
        elementwise_op(state, activator.backward)
        self.delta_list[k] = np.dot(np.dot(self.delta_list[k + 1].T, self.W), np.diag(state[:, 0])).T
        
    def calc_gradient(self):
        self.gradient_list = [np.zeros((self.state_width, self.state_width)) for _ in range(self.times)]
        for t in range(self.times): self.calc_gradient_t(t)
        self.gradient = reduce(lambda a, b: a + b, self.gradient_list, self.gradient_list[0])
    
    def calc_gradient_t(self, t):
        gradient = np.dot(self.delta_list[t], self.state_list[t-1].T)
        self.gradient_list[t] = gradient
        
    def update(self): self.W -= self.learning_rate * self.gradient
    
    def reset_state(self):
        self.times = 0
        self.state_list = []
        self.state_list.append(np.zeros((self.state_width, 1)))
        
def gradient_check():
    error_function = lambda o: o.sum()
    rl = RecurrentLayer(3, 2, IdentityActivator(), 1e-3)
    x, d = data_set()
    rl.forward(x[0])
    rl.forward(x[1])
    sensitivity_array = np.ones(rl.state_list[-1].shape, dtype=np.float64)
    rl.backward(sensitivity_array, IdentityActivator())
    epsilon = 10e-4
    for i in range(rl.W.shape[0]):
        for j in range(rl.W.shape[1]):
            rl.W[i, j] += epsilon
            rl.reset_state()
            rl.forward(x[0])
            rl.forward(x[1])
            error1 = error_function(rl.state_list[-1])
            rl.W[i, j] -= 2 * epsilon
            rl.reset_state()
            rl.forward(x[0])
            rl.forward(x[1])
            error2 = error_function(rl.state_list[-1])
            expect_grad = (error1 - error2) / (2 * epsilon)
            rl.W[i, j] += epsilon
            print(f'weight({i},{j}): expected - computed: {expect_grad} - {rl.gradient[i, j]}')