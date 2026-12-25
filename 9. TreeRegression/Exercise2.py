from matplotlib import pyplot as plt
import numpy as np
from pathlib import Path
import types

from Exercise1 import bin_split_dataset

DATASET_DIR = Path(__file__).parent / "dataset"

def load_data(filename):
    data_file = DATASET_DIR / filename
    dataMat = []
    with open(data_file) as fr:
        for line in fr.readlines():
            curLine = line.strip().split('\t')
            fltLine = list(map(float, curLine))
            dataMat.append(fltLine)
    return dataMat

def plot_data(filename):
    data = load_data(filename)
    n = len(data)
    xcord, ycord = [], []
    for i in range(n):
        xcord.append(data[i][0])
        ycord.append(data[i][1])
    
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(xcord, ycord, s=20, c='blue', alpha=.5)
    plt.title('Data Points')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.show()
    
def reg_leaf(dataset):
    return np.mean(dataset[:, -1])

def reg_err(dataset):
    return np.var(dataset[:, -1]) * np.shape(dataset)[0]

def choose_best_split(dataset, leaf_type=reg_leaf, err_type=reg_err, ops=(1, 4)):
    tolS = ops[0]
    tolN = ops[1]
    if len(set(dataset[:, -1].tolist())) == 1:
        return None, leaf_type(dataset)
    
    m, n = np.shape(dataset)
    S = err_type(dataset)
    bestS = np.inf
    bestIndex = 0
    bestValue = 0
    
    for featIndex in range(n - 1):
        for splitVal in set(dataset[:, featIndex].tolist()):
            mat0, mat1 = bin_split_dataset(dataset, featIndex, splitVal)
            if (np.shape(mat0)[0] < tolN) or (np.shape(mat1)[0] < tolN):
                continue
            newS = err_type(mat0) + err_type(mat1)
            if newS < bestS:
                bestIndex = featIndex
                bestValue = splitVal
                bestS = newS
                
    if (S - bestS) < tolS: return None, leaf_type(dataset)
    
    mat0, mat1 = bin_split_dataset(dataset, bestIndex, bestValue)
    if (np.shape(mat0)[0] < tolN) or (np.shape(mat1)[0] < tolN): return None, leaf_type(dataset)
    
    return bestIndex, bestValue
    
def create_tree(dataset, leaf_type=reg_leaf, err_type=reg_err, ops=(1, 4)):
    feat, val = choose_best_split(dataset, leaf_type, err_type, ops)
    if feat is None: return val
    
    ret_tree = {}
    ret_tree['spInd'] = feat
    ret_tree['spVal'] = val
    
    l_set, r_set = bin_split_dataset(dataset, feat, val)
    ret_tree['left'] = create_tree(l_set, leaf_type, err_type, ops)
    ret_tree['right'] = create_tree(r_set, leaf_type, err_type, ops)
    return ret_tree

if __name__ == "__main__":
    # plot_data("ex00.txt")
    myDat = np.array(load_data("ex00.txt"))
    # feature, value = choose_best_split(myDat)
    # print("Best Feature Index:", feature)
    # print("Best Split Value:", value)
    print(create_tree(myDat))