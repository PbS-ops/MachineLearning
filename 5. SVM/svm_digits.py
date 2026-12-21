import numpy as np
from matplotlib import pyplot as plt
import random
from pathlib import Path

from svmMLiA import (optStruct, kernel_trans, load_dataset,
                     calc_ek, select_j, update_ek, clip_alpha,
                     inner_l, smoP)

DATASET_PATH = Path(__file__).parent.parent / "1. knn" / "dataset" / "3.数字识别"

def select_jrand(i, m):
    j = i
    while j == i: j = random.randint(0, m - 1)
    return j

def img2vector(filename):
    returnVect = np.zeros((1, 1024))
    with open(filename) as fr:
        for i in range(32):
            lineStr = fr.readline()
            for j in range(32): returnVect[0, 32 * i + j] = int(lineStr[j])
    return returnVect

def load_images(dirName):
    hwLabels = []
    trainingFileList = list(dirName.iterdir())
    m = len(trainingFileList)
    trainingMat = np.zeros((m, 1024))
    for i, file in enumerate(trainingFileList):
        fileStr = file.stem
        classNumStr = int(fileStr.split('_')[0])
        if classNumStr == 9: hwLabels.append(-1)
        else: hwLabels.append(1)
        trainingMat[i, :] = img2vector(file)
    return trainingMat, hwLabels

def test_digits(kTup=('rbf', 10)):
    dataArr, labelArr = load_images(DATASET_PATH / "trainingDigits")
    dataArr, labelArr = np.array(dataArr), np.array(labelArr)
    b, alphas = smoP(dataArr, labelArr, 200, 0.0001, 10, kTup)
    svInd = np.nonzero(alphas > 0)[0]
    sVs = dataArr[svInd]
    labelSV = labelArr[svInd]
    print(f"支持向量数量: {len(sVs)}")
    m, n = dataArr.shape
    errorCount = 0
    for i in range(m):
        kernelEval = kernel_trans(sVs, dataArr[i, :], kTup)
        predict = float(np.dot((alphas[svInd] * labelSV).T, kernelEval) + b)
        if np.sign(predict) != np.sign(labelArr[i]): errorCount += 1
    print(f"训练集错误率: {errorCount / m}")

    dataArr, labelArr = load_images(DATASET_PATH / "testDigits")
    dataArr, labelArr = np.array(dataArr), np.array(labelArr)
    m, n = dataArr.shape
    errorCount = 0
    for i in range(m):
        kernelEval = kernel_trans(sVs, dataArr[i, :], kTup)
        predict = float(np.dot((alphas[svInd] * labelSV).T, kernelEval) + b)
        if np.sign(predict) != np.sign(labelArr[i]): errorCount += 1
    print(f"测试集错误率: {errorCount / m}")

if __name__ == "__main__":
    test_digits()