import numpy as np

from cnn_demo import IdentityActivator

class SigmoidActivator:
    def forward(self, weighted_input): return 1.0 / (1.0 + np.exp(-weighted_input))
    def backward(self, output): return output * (1 - output)

class TanhActivator:
    def forward(self, weighted_input): return np.tanh(weighted_input)
    def backward(self, output): return 1 - output ** 2

class LstmLayer:
    def __init__(self, input_width, states_width, learning_rate):
        self.input_width,  self.states_width = input_width, states_width
        self.learning_rate = learning_rate

        self.gate_activator = SigmoidActivator()
        self.output_activator = TanhActivator()

        self.times = 0

        self.c_list = self.init_state_vec()
        self.h_list = self.init_state_vec()
        self.f_list = self.init_state_vec()
        self.i_list = self.init_state_vec()
        self.o_list = self.init_state_vec()
        self.ct_list = self.init_state_vec()

        self.Wfh, self.Wfx, self.bf = (self.init_weight_mat())
        self.Wih, self.Wix, self.bi = (self.init_weight_mat())
        self.Woh, self.Wox, self.bo = (self.init_weight_mat())
        self.Wch, self.Wcx, self.bc = (self.init_weight_mat())

    def init_state_vec(self): return [np.zeros((self.states_width, 1))]
    def init_delta(self): return [np.zeros((self.states_width, 1))]

    def init_weight_mat(self):
        Wh = np.random.uniform(-1e-4, 1e-4, (self.states_width, self.states_width))
        Wx = np.random.uniform(-1e-4, 1e-4, (self.states_width, self.input_width))
        b = np.zeros((self.states_width, 1))
        return Wh, Wx, b

    def forward(self, x):
        self.times += 1
        # Forget Gate
        fg = self.calc_gate(x, self.Wfx, self.Wfh, self.bf, self.gate_activator)
        self.f_list.append(fg)
        # Input Gate
        ig = self.calc_gate(x, self.Wix, self.Wih, self.bi, self.gate_activator)
        self.i_list.append(ig)
        # Output Gate
        og = self.calc_gate(x, self.Wox, self.Woh, self.bo, self.gate_activator)
        self.o_list.append(og)
        # Instant State
        ct = self.calc_gate(x, self.Wcx, self.Wch, self.bc, self.output_activator)
        self.ct_list.append(ct)
        # Cell State
        c = fg * self.c_list[self.times - 1] + ig * ct
        self.c_list.append(c)
        # Output
        h = og * self.output_activator.forward(c)
        self.h_list.append(h)

    def calc_gate(self, x, Wx, Wh, b, activator):
        h = self.h_list[self.times - 1]
        net = np.dot(Wx, x) + np.dot(Wh, h) + b
        gate = activator.forward(net)
        return gate

    def backward(self, x, delta_h, activator):
        self.calc_delta(delta_h, activator)
        self.calc_gradient(x)

    def calc_delta(self, delta_h, activator):
        self.delta_h_list, self.delta_o_list, self.delta_i_list, self.delta_f_list, self.delta_ct_list = \
            self.init_delta(), self.init_delta(), self.init_delta(), self.init_delta(), self.init_delta()
        self.delta_h_list[-1] = delta_h
        for k in range(self.times, 0, -1): self.calc_delta_k(k)

    def calc_delta_k(self, k):
        ig, og, fg, ct, c = self.i_list[k], self.o_list[k], self.f_list[k], self.ct_list[k], self.c_list[k]
        c_prev = self.c_list[k-1]
        tanh_c = self.output_activator.forward(c)
        delta_k = self.delta_h_list[k]

        delta_o = delta_k * tanh_c * self.gate_activator.backward(og)
        delta_f = delta_k * og * (1 - tanh_c ** 2) * c_prev * self.gate_activator.backward(fg)
        delta_i = delta_k * og * (1 - tanh_c ** 2) * ct * self.gate_activator.backward(ig)
        delta_ct = delta_k * og * (1 - tanh_c ** 2) * ig * self.gate_activator.backward(ct)
        delta_h_prev = (
            np.dot(delta_o.transpose(), self.Woh) + 
            np.dot(delta_i.transpose(), self.Wih) + 
            np.dot(delta_f.transpose(), self.Wfh) + 
            np.dot(delta_ct.transpose(), self.Wch)
        ).transpose()

        self.delta_h_list[k-1] = delta_h_prev
        self.delta_o_list[k] = delta_o
        self.delta_i_list[k] = delta_i
        self.delta_f_list[k] = delta_f
        self.delta_ct_list[k] = delta_ct

    def calc_gradient(self, x):
        self.Wfh_grad, self.Wfx_grad, self.bf_grad = self.init_weight_gradient_mat()
        self.Wih_grad, self.Wix_grad, self.bi_grad = self.init_weight_gradient_mat()
        self.Woh_grad, self.Wox_grad, self.bo_grad = self.init_weight_gradient_mat()
        self.Wch_grad, self.Wcx_grad, self.bc_grad = self.init_weight_gradient_mat()

        for t in range(self.times, 0, -1):
            Wfh_grad, bf_grad, Wih_grad, bi_grad, Woh_grad, bo_grad, Wch_grad, bc_grad = self.calc_gradient_t(t)
            self.Wfh_grad += Wfh_grad
            self.bf_grad += bf_grad
            self.Wih_grad += Wih_grad
            self.bi_grad += bi_grad
            self.Woh_grad += Woh_grad
            self.bo_grad += bo_grad
            self.Wch_grad += Wch_grad
            self.bc_grad += bc_grad
            print(f'-----{t}-----')
            print(Wfh_grad)
            print(self.Wfh_grad)

        xt = x.transpose()
        self.Wfx_grad = np.dot(self.delta_f_list[-1], xt)
        self.Wix_grad = np.dot(self.delta_i_list[-1], xt)
        self.Wox_grad = np.dot(self.delta_o_list[-1], xt)
        self.Wcx_grad = np.dot(self.delta_ct_list[-1], xt)

    def init_weight_gradient_mat(self):
        Wh_grad = np.zeros((self.states_width, self.states_width))
        Wx_grad = np.zeros((self.states_width, self.input_width))
        b_grad = np.zeros((self.states_width, 1))
        return Wh_grad, Wx_grad, b_grad

    def calc_gradient_t(self, t):
        h_prev = self.h_list[t-1].transpose()
        delta_f_t = self.delta_f_list[t]
        delta_i_t = self.delta_i_list[t]
        delta_o_t = self.delta_o_list[t]
        delta_ct_t = self.delta_ct_list[t]

        Wfh_grad = np.dot(delta_f_t, h_prev)
        bf_grad = delta_f_t
        Wih_grad = np.dot(delta_i_t, h_prev)
        bi_grad = delta_i_t
        Woh_grad = np.dot(delta_o_t, h_prev)
        bo_grad = delta_o_t
        Wch_grad = np.dot(delta_ct_t, h_prev)
        bc_grad = delta_ct_t

        return Wfh_grad, bf_grad, Wih_grad, bi_grad, Woh_grad, bo_grad, Wch_grad, bc_grad

    def update(self):
        self.Wfh -= self.learning_rate * self.Whf_grad
        self.Wfx -= self.learning_rate * self.Whx_grad
        self.bf -= self.learning_rate * self.bf_grad
        self.Wih -= self.learning_rate * self.Whi_grad
        self.Wix -= self.learning_rate * self.Whi_grad
        self.bi -= self.learning_rate * self.bi_grad
        self.Woh -= self.learning_rate * self.Wof_grad
        self.Wox -= self.learning_rate * self.Wox_grad
        self.bo -= self.learning_rate * self.bo_grad
        self.Wch -= self.learning_rate * self.Wcf_grad
        self.Wcx -= self.learning_rate * self.Wcx_grad
        self.bc -= self.learning_rate * self.bc_grad

    def reset_state(self):
        self.times = 0
        self.c_list = self.init_state_vec()
        self.h_list = self.init_state_vec()
        self.f_list = self.init_state_vec()
        self.i_list = self.init_state_vec()
        self.o_list = self.init_state_vec()
        self.ct_list = self.init_state_vec()

def dataset():
    x = [
        np.array([[1], [2], [3]]),
        np.array([[2], [3], [4]]),
    ]
    d = np.array([[1], [2]])
    return x, d

def gradient_check():
    error_function = lambda o: o.sum()
    
    lstm = LstmLayer(3, 2, 1e-3)
    
    x, d = dataset()
    lstm.forward(x[0])
    lstm.forward(x[1])

    sensitivity_map = np.ones(lstm.h_list[-1].shape, dtype=np.float64)
    lstm.backward(x[1], sensitivity_map, IdentityActivator())
    epsilon = 1e-4
    for i in range(lstm.Wfx.shape[0]):
        for j in range(lstm.Wfx.shape[1]):
            lstm.Wfx[i, j] += epsilon
            lstm.reset_state()
            lstm.forward(x[0])
            lstm.forward(x[1])
            err1 = error_function(lstm.h_list[-1])
            
            lstm.Wfx[i, j] -= 2 * epsilon
            lstm.reset_state()
            lstm.forward(x[0])
            lstm.forward(x[1])
            err2 = error_function(lstm.h_list[-1])
            
            expect_grad = (err1 - err2) / (2 * epsilon)
            lstm.Wfx[i, j] += epsilon
            
            print(f'Weight({i},{j}): expected gradient: {expect_grad}, backpropagation gradient: {lstm.Wfx_grad[i, j]}')
    return lstm

