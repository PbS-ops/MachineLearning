import numpy as np

from Exercise1 import bin_split_dataset
from Exercise2 import load_data, create_tree

def isTree(obj):
    return isinstance(obj, dict) and 'spInd' in obj and 'spVal' in obj and 'left' in obj and 'right' in obj

def get_mean(tree):
    if isTree(tree['right']): tree['right'] = get_mean(tree['right'])
    if isTree(tree['left']): tree['left'] = get_mean(tree['left'])
    return (tree['left'] + tree['right']) / 2.0

def prune(tree, test_data):
    if np.shape(test_data)[0] == 0: return get_mean(tree)
    if isTree(tree['left']) or isTree(tree['right']): lSet, rSet = bin_split_dataset(test_data, tree['spInd'], tree['spVal'])
    if isTree(tree['left']): tree['left'] = prune(tree['left'], lSet)
    if isTree(tree['right']): tree['right'] = prune(tree['right'], rSet)
    if not isTree(tree['left']) and not isTree(tree['right']):
        lSet, rSet = bin_split_dataset(test_data, tree['spInd'], tree['spVal'])
        errNoMerge = np.sum(np.power(lSet[:, -1] - tree['left'], 2)) + np.sum(np.power(rSet[:, -1] - tree['right'], 2))
        treeMean = (tree['left'] + tree['right']) / 2.0
        errorMerge = np.sum(np.power(test_data[:, -1] - treeMean, 2))
        if errorMerge < errNoMerge: return treeMean
        else: return tree
    return tree

if __name__ == "__main__":
    train_filename = 'ex2.txt'
    train_Data = load_data(train_filename)
    train_Mat = np.array(train_Data)
    tree = create_tree(train_Mat)
    print(tree)
    test_filename = 'ex2test.txt'
    test_Data = load_data(test_filename)
    test_Mat = np.array(test_Data)
    print(prune(tree, test_Mat))