import numpy as np

def bin_split_dataset(dataset, feature, value):
    mat0 = dataset[np.nonzero(dataset[:, feature] > value)[0], :]
    mat1 = dataset[np.nonzero(dataset[:, feature] <= value)[0], :]
    return mat0, mat1

if __name__ == "__main__":
    testMat = np.eye(4)
    mat0, mat1 = bin_split_dataset(testMat, 1, 0.5)
    print("mat0:\n", mat0)
    print("mat1:\n", mat1)