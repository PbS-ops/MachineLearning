import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from Exercise1 import adaBoost_train, adaClassify

DATASET_PATH = Path(__file__).parent.parent / "4. LogisticRegression" / "dataset"

def load_data(filename):
    numFeat = len(open(DATASET_PATH / filename).readline().split('\t')) - 1
    dataMat, labelMat = [], []
    with open(DATASET_PATH / filename) as fr:
        for line in fr.readlines():
            lineArr = []
            curLine = line.strip().split('\t')
            for i in range(numFeat): lineArr.append(float(curLine[i]))
            dataMat.append(lineArr)
            labelMat.append(float(curLine[-1]) if curLine[-1] != '0' else 1)
    return np.array(dataMat), np.array(labelMat)

if __name__ == "__main__":
    dataArr, labelArr = load_data("horseColicTraining.txt")
    weakClassArr, aggClassEst = adaBoost_train(dataArr, labelArr)
    testArr, testLabelArr = load_data("horseColicTest.txt")
    print(weakClassArr)
    predictions = adaClassify(dataArr, weakClassArr)
    print(f"Training error rate: {np.mean(predictions != labelArr.reshape(-1, 1)):.3f}")
    predictions = adaClassify(testArr, weakClassArr)
    print(f"Test error rate: {np.mean(predictions != testLabelArr.reshape(-1, 1)):.3f}")
    