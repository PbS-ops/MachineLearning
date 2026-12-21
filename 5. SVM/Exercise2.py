import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "dataset"

def showData(dataMat, labelMat):
    data_plus, data_minus = [], []
    for i in range(len(dataMat)):
        if labelMat[i] == 1: data_plus.append(dataMat[i])
        else: data_minus.append(dataMat[i])
    data_plus = np.array(data_plus)
    data_minus = np.array(data_minus)
    plt.scatter(data_plus[:, 0], data_plus[:, 1], c='r', marker='o')
    plt.scatter(data_minus[:, 0], data_minus[:, 1], c='b', marker='x')
    plt.show()

def load_dataset(fileName):
    dataMat, labelMat = [], []
    with open(fileName) as fr:
        for line in fr.readlines():
            lineArr = line.strip().split('\t')
            dataMat.append([float(lineArr[0]), float(lineArr[1])])
            labelMat.append(float(lineArr[2]))
    return dataMat, labelMat

if __name__ == "__main__":
    dataMat, labelMat = load_dataset(DATASET_DIR / "testSetRBF.txt")
    showData(dataMat, labelMat)