from Exercise2 import sigmoid, stocGradAscent0, gradAscend
from pathlib import Path
import numpy as np

DATA_SET = Path(__file__).parent / 'dataset'

def colicTest():
    trainSet, trainLabels = [], []
    trainFile = open(DATA_SET / 'horseColicTraining.txt')
    testFile = open(DATA_SET / 'horseColicTest.txt')
    for line in trainFile.readlines():
        currLine = line.strip().split('\t')
        lineArr = []
        for i in range(len(currLine) - 1): lineArr.append(float(currLine[i]))
        trainSet.append(lineArr)
        trainLabels.append(float(currLine[-1]))
        
    trainSet = np.array(trainSet)
    mean = trainSet.mean(axis=0)
    std = trainSet.std(axis=0)
    std[std == 0] = 1
    trainSet = (trainSet - mean) / std
    # trainWeights, _ = stocGradAscent0(np.array(trainSet), trainLabels, 500)
    trainWeights, _ = gradAscend(np.array(trainSet), trainLabels); trainWeights = trainWeights.reshape(-1)
    errorCount, numTestVecs = 0, 0.0
    for line in testFile.readlines():
        numTestVecs += 1.0
        currLine = line.strip().split('\t')
        lineArr = []
        for i in range(len(currLine) - 1): lineArr.append(float(currLine[i]))
        lineArr = (np.array(lineArr) - mean) / std
        if int(classifyVector(np.array(lineArr), trainWeights)) != int(currLine[-1]): errorCount += 1
    errorRate = (float(errorCount) / numTestVecs)
    print(f'The error rate of this test is: {errorRate}')
    
    trainFile.close()
    testFile.close()

def classifyVector(inX, weights):
    prob = sigmoid(sum(inX * weights))
    return 1 if prob > 0.5 else 0

if __name__ == '__main__':
    colicTest()