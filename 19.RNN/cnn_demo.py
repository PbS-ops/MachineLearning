import numpy as np

def elementwise_op(array, op):
    for i in np.nditer(array, op_flags=['readwrite']):
        i[...] = op(i)

def conv(input_array, kernel_array, output_array, stride, bias):
    channel_num = input_array.ndim
    output_height, output_width = output_array.shape
    kernel_width, kernel_height = kernel_array.shape[-1], kernel_array.shape[-2]
    for i in range(output_height):
        for j in range(output_width):
            output_array[i, j] = (get_patch(input_array, i, j, kernel_width, kernel_height, stride) * kernel_array).sum() + bias

def padding(input_array, zp):
    '''zp为整数时高和宽填充相同，为元组时表示(高方向填充, 宽方向填充)'''
    zp_h, zp_w = zp if isinstance(zp, tuple) else (zp, zp)
    if zp_h == 0 and zp_w == 0: return input_array
    else:
        if input_array.ndim == 3:
            input_depth, input_height, input_width = input_array.shape
            padded_array = np.zeros((input_depth, input_height + 2 * zp_h, input_width + 2 * zp_w))
            padded_array[:, zp_h:zp_h + input_height, zp_w:zp_w + input_width] = input_array
            return padded_array
        elif input_array.ndim == 2:
            input_height, input_width = input_array.shape
            padded_array = np.zeros((input_height + 2 * zp_h, input_width + 2 * zp_w))
            padded_array[zp_h:zp_h + input_height, zp_w:zp_w + input_width] = input_array
            return padded_array

def get_patch(input_array, i, j, filter_width, filter_height, stride):
    '''获取输出位置(i, j)对应的输入区域，支持2D(H, W)和3D(D, H, W)输入'''
    start_i, start_j = i * stride, j * stride
    return input_array[..., start_i:start_i + filter_height, start_j:start_j + filter_width]

def get_max_index(array):
    '''获取2D数组中最大值的位置(行, 列)'''
    return np.unravel_index(array.argmax(), array.shape)

class ConvLayer:
    def __init__(self, input_shape, channel_num, filter_size, filter_num, zero_padding, stride, activator, learning_rate):
        self.input_width, self.input_height = input_shape
        self.channel_num = channel_num
        self.filter_width, self.filter_height = filter_size
        self.filter_num = filter_num
        self.zero_padding = zero_padding
        self.stride = stride
        
        self.output_width = ConvLayer.calculate_output_size(self.input_width, self.filter_width, zero_padding, stride)
        self.output_height = ConvLayer.calculate_output_size(self.input_height, self.filter_height, zero_padding, stride)
        self.output_array = np.zeros((self.filter_num, self.output_height, self.output_width))
        
        self.filters = [Filter(self.filter_width, self.filter_height, self.channel_num) for _ in range(self.filter_num)]
        self.activator, self.learning_rate = activator, learning_rate
    
    @staticmethod
    def calculate_output_size(input_size, filter_size, zero_padding, stride): return (input_size - filter_size + 2 * zero_padding) // stride + 1
    
    def forward(self, input_array):
        self.input_array = input_array
        self.padded_input_array = padding(input_array, self.zero_padding)
        for f in range(self.filter_num):
            filter = self.filters[f]
            conv(self.padded_input_array, filter.get_weights(), self.output_array[f], self.stride, filter.get_bias())
        elementwise_op(self.output_array, self.activator.forward)
        
    def bp_sensitivity_map(self, sensitivity_array, activator):
        expanded_array = self.expand_sensitivity_map(sensitivity_array)
        expanded_height, expanded_width = expanded_array.shape[1:]
        zp_h = (self.input_height + self.filter_height - 1 - expanded_height) // 2
        zp_w = (self.input_width + self.filter_width - 1 - expanded_width) // 2
        padded_array = padding(expanded_array, (zp_h, zp_w))
        self.delta_array = self.create_delta_array()
        
        for f in range(self.filter_num):
            filter = self.filters[f]
            flipped_weights = np.array(list(map(lambda i: np.rot90(i, 2), filter.get_weights())))
            delta_array = self.create_delta_array()
            for d in range(delta_array.shape[0]): conv(padded_array[f], flipped_weights[d], delta_array[d], 1, 0)
            self.delta_array += delta_array
        
        derivative_array = np.array(self.input_array)
        elementwise_op(derivative_array, activator.backward)
        self.delta_array *= derivative_array
    
    def expand_sensitivity_map(self, sensitivity_array):
        depth = sensitivity_array.shape[0]
        # 确定扩展后sensitivity map的大小
        # 计算stride为1时sensitivity map的大小
        expanded_width = (self.input_width - 
            self.filter_width + 2 * self.zero_padding + 1)
        expanded_height = (self.input_height - 
            self.filter_height + 2 * self.zero_padding + 1)
        # 构建新的sensitivity_map
        expand_array = np.zeros((depth, expanded_height, 
                                 expanded_width))
        # 从原始sensitivity map拷贝误差值
        for i in range(self.output_height):
            for j in range(self.output_width):
                i_pos = i * self.stride
                j_pos = j * self.stride
                expand_array[:,i_pos,j_pos] = \
                    sensitivity_array[:,i,j]
        return expand_array
    
    def create_delta_array(self): return np.zeros((self.channel_num, self.input_height, self.input_width))
    
    def bp_gradient(self, sensitivity_array):
        # 处理卷积步长，对原始sensitivity map进行扩展
        expanded_array = self.expand_sensitivity_map(
            sensitivity_array)
        for f in range(self.filter_num):
            # 计算每个权重的梯度
            filter = self.filters[f]
            for d in range(filter.weights.shape[0]):
                conv(self.padded_input_array[d], 
                     expanded_array[f],
                     filter.weights_grad[d], 1, 0)
            # 计算偏置项的梯度
            filter.bias_grad = expanded_array[f].sum()
    
    def update(self):
        for filter in self.filters: filter.update(self.learning_rate)
        
class Filter:
    def __init__(self, width, height, depth):
        self.weights = np.random.uniform(-1e-4, 1e-4, (depth, height, width))
        self.bias = 0
        self.weights_grad = np.zeros(self.weights.shape)
        self.bias_grad = 0
        
    def __repr__(self): return f"Filter(weights={self.weights}, bias={self.bias})"
    def get_weights(self): return self.weights
    def get_bias(self): return self.bias
    
    def update(self, learning_rate):
        self.weights -= learning_rate * self.weights_grad
        self.bias -= learning_rate * self.bias_grad
        
class ReluActivator:
    def forward(self, weighted_input): return max(0, weighted_input)
    def backward(self, output): return 1 if output > 0 else 0
    
class IdentityActivator:
    def forward(self, weighted_input): return weighted_input
    def backward(self, output): return 1

class MaxPoolingLayer(object):
    def __init__(self, input_width, input_height, 
                 channel_number, filter_width, 
                 filter_height, stride):
        self.input_width = input_width
        self.input_height = input_height
        self.channel_number = channel_number
        self.filter_width = filter_width
        self.filter_height = filter_height
        self.stride = stride
        self.output_width = int((input_width - 
            filter_width) / self.stride + 1)
        self.output_height = int((input_height -
            filter_height) / self.stride + 1)
        self.output_array = np.zeros((self.channel_number,
            self.output_height, self.output_width))
 
    def forward(self, input_array):
        for d in range(self.channel_number):
            for i in range(self.output_height):
                for j in range(self.output_width):
                    self.output_array[d,i,j] = (    
                        get_patch(input_array[d], i, j,
                            self.filter_width, 
                            self.filter_height, 
                            self.stride).max())
 
    def backward(self, input_array, sensitivity_array):
        self.delta_array = np.zeros(input_array.shape)
        for d in range(self.channel_number):
            for i in range(self.output_height):
                for j in range(self.output_width):
                    patch_array = get_patch(
                        input_array[d], i, j,
                        self.filter_width, 
                        self.filter_height, 
                        self.stride)
                    k, l = get_max_index(patch_array)
                    self.delta_array[d, 
                        i * self.stride + k, 
                        j * self.stride + l] += \
                        sensitivity_array[d,i,j]
    
def init_test():
    a = np.array(
        [[[0,1,1,0,2],
          [2,2,2,2,1],
          [1,0,0,2,0],
          [0,1,1,0,0],
          [1,2,0,0,2]],
         [[1,0,2,2,0],
          [0,0,0,2,0],
          [1,2,1,2,1],
          [1,0,0,0,0],
          [1,2,1,1,1]],
         [[2,1,2,0,0],
          [1,0,0,1,0],
          [0,2,1,0,1],
          [0,1,2,2,2],
          [2,1,0,0,1]]])
    b = np.array(
        [[[0,1,1],
          [2,2,2],
          [1,0,0]],
         [[1,0,2],
          [0,0,0],
          [1,2,1]]])
    cl = ConvLayer((5, 5), 3, (3, 3), 2, 1, 2, IdentityActivator(), 0.001)
    cl.filters[0].weights = np.array(
        [[[-1,1,0],
          [0,1,0],
          [0,1,1]],
         [[-1,-1,0],
          [0,0,0],
          [0,-1,0]],
         [[0,0,-1],
          [0,1,0],
          [1,-1,-1]]], dtype=np.float64)
    cl.filters[0].bias=1
    cl.filters[1].weights = np.array(
        [[[1,1,-1],
          [-1,-1,1],
          [0,-1,1]],
         [[0,1,0],
         [-1,0,-1],
          [-1,1,0]],
         [[-1,0,0],
          [-1,0,1],
          [-1,0,0]]], dtype=np.float64)
    return a, b, cl
