from functools import reduce
import random

class Node():
    def __init__(self, layer_index, node_index):
        self.layer_index = layer_index
        self.node_index = node_index
        self.downstream, self.upstream = [], []
        self.output, self.delta = 0, 0
        
    def calc_output(self):
        output = reduce(lambda ret, conn: ret + conn.upstream_node.output * conn.weight, self.upstream, 0)
        self.output = self.sigmoid(output)
        
    def calc_hidden_layer_delta(self):
        downstream_delta = reduce(lambda ret, conn: ret + conn.downstream_node.delta * conn.weight, self.downstream, 0)
        self.delta = self.output * (1 - self.output) * downstream_delta
        
    def calc_output_layer_delta(self, label):
        self.delta = self.output * (1 - self.output) * (label - self.output)
    
    def set_output(self, output): self.output = output
    def append_downstream_connection(self, conn): self.downstream.append(conn)
    def append_upstream_connection(self, conn): self.upstream.append(conn)
    
    def __str__(self):
        node_str = f'{self.layer_index}-{self.node_index}: output: {self.output}, delta: {self.delta}'
        downstream_str = reduce(lambda ret, conn: ret + f'\n\t{conn}', self.downstream, '')
        upstream_str = reduce(lambda ret, conn: ret + f'\n\t{conn}', self.upstream, '')
        return f'{node_str}\nDownstream: {downstream_str}\nUpstream: {upstream_str}'
    
class ConstNode:
    def __init__(self, layer_index, node_index):
        self.layer_index = layer_index
        self.node_index = node_index
        self.downstream = []
        self.output = 1
        
    def calc_hidden_layer_delta(self):
        downstream_delta = reduce(lambda ret, conn: ret + conn.downstream_node.delta * conn.weight, self.downstream, 0)
        self.delta = self.output * (1 - self.output) * downstream_delta
    
    def append_downstream_connection(self, conn): self.downstream.append(conn)
    
    def __str__(self):
        node_str = f'{self.layer_index}-{self.node_index}: output: {self.output}, delta: {self.delta}'
        downstream_str = reduce(lambda ret, conn: ret + f'\n\t{conn}', self.downstream, '')
        return f'{node_str}\nDownstream: {downstream_str}'
    
class Layer:
    def __init__(self, layer_index, node_count):
        self.layer_index = layer_index
        self.node = [Node(layer_index, i) for i in range(node_count)]
        self.node.append(ConstNode(layer_index, node_count))
        
    def set_output(self, data):
        for i in range(len(data)): self.node[i].set_output(data[i])
        
    def calc_output(self):
        for node in self.node[:-1]: node.calc_output()
        
    def dump(self):
        for node in self.node: print(node)
        
class Connection:
    def __init__(self, upstream_node, downstream_node):
        self.upstream_node, self.downstream_node = upstream_node, downstream_node
        self.weight = random.uniform(-0.1, 0.1)
        self.gradient = 0.0
        
    def calc_gradient(self): self.gradient = self.downstream_node.delta * self.upstream_node.output
    def get_gradient(self): return self.gradient
    
    def update_weight(self, rate):
        self.calc_gradient()
        self.weight += rate * self.gradient
        
    def __str__(self):
        return f'{self.upstream_node.layer_index}-{self.upstream_node.node_index} -> {self.downstream_node.layer_index}-{self.downstream_node.node_index}: weight: {self.weight}, gradient: {self.gradient}'

class Connections:
    def __init__(self): self.connections = []
    def add_connection(self, connection): self.connections.append(connection)
    def dump(self):
        for conn in self.connections: print(conn)
    
class Network:
    def __init__(self, layers):
        self.connections = Connections()
        self.layers = [Layer(i, layers[i]) for i in range(len(layers))]
        for layer in range(len(self.layers) - 1):
            connections = [
                Connection(upstream_node, downstream_node)
                for upstream_node in self.layers[layer].node
                for downstream_node in self.layers[layer + 1].node[:-1]
            ]
            for conn in connections:
                self.connections.add_connection(conn)
                conn.downstream_node.append_upstream_connection(conn)
                conn.upstream_node.append_downstream_connection(conn)
                
    def train(self, labels, dataset, rate, iteration):
        for _ in range(iteration):
            for d in range(len(dataset)):
                self.train_one_sample(labels[d], dataset[d], rate)
    
    def train_one_sample(self, label, sample, rate):
        self.predict(sample)
        self.calc_delta(label)
        self.update_weight(rate)
    
    def calc_delta(self, label):
        output_nodes = self.layers[-1].node
        for i in range(len(label)): output_nodes[i].calc_output_layer_delta(label[i])
        for layer in self.layers[-2::-1]: 
            for node in layer.node: node.calc_hidden_layer_delta()
            
    def update_weight(self, rate):
        for layer in self.layers[:-1]:
            for node in layer.node:
                for conn in node.downstream: conn.update_weight(rate)
                
    def calc_gradient(self):
        for layer in self.layers[:-1]:
            for node in layer.node:
                for conn in node.downstream: conn.calc_gradient()
                
    def get_gradient(self, label, sample):
        self.predict(sample)
        self.calc_delta(label)
        self.calc_gradient()
        
    def predict(self, sample):
        self.layers[0].set_output(sample)
        for i in range(1, len(self.layers)): self.layers[i].calc_output()
        return list(map(lambda node: node.output, self.layers[-1].node[:-1]))
    
    def dump(self):
        for layer in self.layers: layer.dump()

def gradient_check(network, sample_feature, sample_label):
    epsilon = 1e-4
    network_error = lambda vec1, vec2: 0.5 * reduce(lambda a, b: a + b, map(lambda v: (v[0] - v[1]) ** 2, zip(vec1, vec2)))
    network.get_gradient(sample_label, sample_feature)
    for conn in network.connections.connections:
        actual_gradient = conn.get_gradient()
        conn.weight += epsilon
        error1 = network_error(network.predict(sample_feature), sample_label)
        conn.weight -= 2 * epsilon
        error2 = network_error(network.predict(sample_feature), sample_label)
        expect_gradient = (error2 - error1) / (2 * epsilon)
        print(f'weight: {conn.weight}, actual gradient: {actual_gradient}, expect gradient: {expect_gradient}')