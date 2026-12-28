from bp import *
from datetime import datetime

class Loader:
    def __init__(self, path, count): self.path, self.count = path, count
    
    def get_file_content(self):
        f = open(self.path, 'rb')
        content = f.read()
        f.close()
        return content
    
class ImageLoader(Loader):
    def get_picture(self, content, index):
        start = index * 28 * 28 + 16
        picture = []
        for i in range(28):
            picture.append([])
            for j in range(28):
                picture[i].append(content[start + i * 28 + j])
        return picture
    
    def get_one_sample(self, picture):
        return [picture[i][j] for i in range(28) for j in range(28)]
    
    def load(self):
        content = self.get_file_content()
        return [self.get_one_sample(self.get_picture(content, index)) for index in range(self.count)]
    
class LabelLoader(Loader):
    def load(self):
        content = self.get_file_content()
        return [self.norm(content[index + 8]) for index in range(self.count)]
    
    def norm(self, label):
        return [0.9 if i == label else 0.1 for i in range(10)]
    
def get_training_dataset():
    image_loader = ImageLoader('train-images.idx3-ubyte', 60000)
    label_loader = LabelLoader('train-labels.idx1-ubyte', 60000)
    return image_loader.load(), label_loader.load()

def get_test_dataset():
    image_loader = ImageLoader('t10k-images.idx3-ubyte', 10000)
    label_loader = LabelLoader('t10k-labels.idx1-ubyte', 10000)
    return image_loader.load(), label_loader.load()

def get_result(vec):
    max_value_index, max_value = 0, 0
    for i in range(len(vec)):
        if vec[i] > max_value: max_value_index, max_value = i, vec[i]
    return max_value_index

def evaluate(network, test_dataset, test_labels):
    error, total = 0, len(test_dataset)
    for i in range(total):
        label, predict = get_result(test_labels[i]), get_result(network.predict(test_dataset[i]))
        if label != predict: error += 1
    return float(error) / float(total)

def train_and_evaluate():
    last_error_ratio, epoch = 1.0, 0
    train_dataset, train_labels = get_training_dataset()
    test_dataset, test_labels = get_test_dataset()
    network = Network([784, 300, 10])
    while True:
        epoch += 1
        network.train(train_labels, train_dataset, 0.3, 1)
        print(f'epoch: {epoch}, error ratio: {evaluate(network, test_dataset, test_labels)}')
        if epoch %10 == 0:
            error_ratio = evaluate(network, test_dataset, test_labels)
            print(f'epoch: {epoch}, error ratio: {error_ratio}')
            if error_ratio > last_error_ratio: break
            else: last_error_ratio = error_ratio
            
if __name__ == '__main__':
    start_time = datetime.now()
    train_and_evaluate()
    print(f'total time: {datetime.now() - start_time}')