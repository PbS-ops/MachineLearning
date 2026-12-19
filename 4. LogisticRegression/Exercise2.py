import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.font_manager import FontProperties

def loadDataset():
    dataMat, labelMat = [], []
    with open(Path(__file__).parent / 'dataset' / 'testSet.txt') as fr:
        for line in fr.readlines():
            lineArr = line.strip().split()
            dataMat.append([1.0, float(lineArr[0]), float(lineArr[1])])
            labelMat.append(int(lineArr[2]))
    return dataMat, labelMat

def plotDataset():
    dataMat, labelMat = loadDataset()
    dataArr = np.array(dataMat)
    n = dataArr.shape[0]
    xcord1, ycord1, xcord2, ycord2 = [], [], [], []
    for i in range(n):
        if int(labelMat[i]) == 1:
            xcord1.append(dataArr[i, 1])
            ycord1.append(dataArr[i, 2])
        else:
            xcord2.append(dataArr[i, 1])
            ycord2.append(dataArr[i, 2])
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(xcord1, ycord1, s=30, c='red', marker='s')
    ax.scatter(xcord2, ycord2, s=30, c='green')
    plt.title('DataSet')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.show()

def sigmoid(inX):
    return 1.0 / (1 + np.exp(-inX))

def gradAscend(dataMatIn, classLabels):
    dataMatrix = np.array(dataMatIn)
    labelMat = np.array(classLabels).reshape(-1, 1)
    n = np.shape(dataMatrix)[1]
    alpha = 0.001
    maxCycles = 500
    weights = np.ones((n, 1))
    weights_array = np.array([])
    for _ in range(maxCycles):
        h = sigmoid(dataMatrix @ weights)
        error = labelMat - h
        weights = weights + alpha * dataMatrix.T @ error
        weights_array = np.append(weights_array, weights)
    weights_array = weights_array.reshape(maxCycles, n)
    return weights, weights_array

def stocGradAscent0(dataMatrix, classLabels, numIter=150):
    m, n = np.shape(dataMatrix)
    weights = np.ones(n)
    weights_array = np.array([])
    for j in range(numIter):
        dataIndex = list(range(m))
        for i in range(m):
            alpha = 4 / (1.0 + j + i) + 0.01
            randomIndex = int(np.random.uniform(0, len(dataIndex)))
            h = sigmoid(np.sum(dataMatrix[dataIndex[randomIndex]] * weights))
            error = classLabels[dataIndex[randomIndex]] - h
            weights = weights + alpha * error * dataMatrix[dataIndex[randomIndex]]
            weights_array = np.append(weights_array, weights, axis=0)
            del dataIndex[randomIndex]
    weights_array = weights_array.reshape(numIter * m, n)
    return weights, weights_array

def plotBestFit(weights):
    dataMat, labelMat = loadDataset()
    dataArr = np.array(dataMat)
    n = np.shape(dataArr)[0]
    xcord1, ycord1, xcord2, ycord2 = [], [], [], []
    for i in range(n):
        if int(labelMat[i]) == 1:
            xcord1.append(dataArr[i, 1])
            ycord1.append(dataArr[i, 2])
        else:
            xcord2.append(dataArr[i, 1])
            ycord2.append(dataArr[i, 2])
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(xcord1, ycord1, s=30, c='red', marker='s', alpha=0.5)
    ax.scatter(xcord2, ycord2, s=30, c='green', alpha=0.5)
    x = np.arange(-3.0, 3.0, 0.1)
    y = (-weights[0] - weights[1] * x) / weights[2]
    ax.plot(x, y)
    plt.title('BestFit')
    plt.xlabel('X')
    plt.ylabel('X2')
    plt.show()

def plotWeights(weights_array1, weights_array2):
    #设置字体格式
    font = FontProperties(fname=r'c:\windows\fonts\simsun.ttc', size=14)
    #将fig画布分隔成1行1列,不共享x轴和y轴,fig画布的大小为(13,8)
    #当nrow=3,nclos=2时,代表fig画布被分为六个区域,axs[0][0]表示第一行第一列
    fig, axs = plt.subplots(nrows=3, ncols=2, sharex=False, sharey=False, figsize=(20, 10))
    x1 = np.arange(0, len(weights_array1), 1)
    #绘制w0与迭代次数的关系
    axs[0][0].plot(x1, weights_array1[:, 0])
    axs0_title_text = axs[0][0].set_title('梯度上升算法：回归系数与迭代次数的关系', fontproperties=font)
    axs0_ylabel_text = axs[0][0].set_ylabel('回归系数w0', fontproperties=font)
    plt.setp(axs0_title_text, size=20, weight='bold', color='black')
    plt.setp(axs0_ylabel_text, size=20, weight='bold', color='black')
    #绘制w1与迭代次数的关系
    axs[1][0].plot(x1, weights_array1[:, 1])
    axs1_ylabel_text = axs[1][0].set_ylabel('回归系数w1', fontproperties=font)
    plt.setp(axs1_ylabel_text, size=20, weight='bold', color='black')
    #绘制w2与迭代次数的关系
    axs[2][0].plot(x1, weights_array1[:, 2])
    axs2_xlabel_text = axs[2][0].set_xlabel('迭代次数', fontproperties=font)
    axs2_ylabel_text = axs[2][0].set_ylabel('回归系数w2', fontproperties=font)
    plt.setp(axs2_xlabel_text, size=20, weight='bold', color='black')
    
    x2 = np.arange(0, len(weights_array2), 1)
    #绘制w0与迭代次数的关系
    axs[0][1].plot(x2, weights_array2[:, 0])
    axs0_title_text = axs[0][1].set_title('改进的随机梯度上升算法：回归系数与迭代次数的关系', fontproperties=font)
    axs0_ylabel_text = axs[0][1].set_ylabel('回归系数w0', fontproperties=font)
    plt.setp(axs0_title_text, size=20, weight='bold', color='black')
    plt.setp(axs0_ylabel_text, size=20, weight='bold', color='black')
    #绘制w1与迭代次数的关系
    axs[1][1].plot(x2, weights_array2[:, 1])
    axs1_ylabel_text = axs[1][1].set_ylabel('回归系数w1', fontproperties=font)
    plt.setp(axs1_ylabel_text, size=20, weight='bold', color='black')
    #绘制w2与迭代次数的关系
    axs[2][1].plot(x2, weights_array2[:, 2])
    axs2_xlabel_text = axs[2][1].set_xlabel('迭代次数', fontproperties=font)
    axs2_ylabel_text = axs[2][1].set_ylabel('回归系数w2', fontproperties=font)
    plt.setp(axs2_xlabel_text, size=20, weight='bold', color='black')
    plt.setp(axs2_ylabel_text, size=20, weight='bold', color='black')
    
    plt.show()

if __name__ == "__main__":
    dataMat, labelMat = loadDataset()
    weights1, weights_array1 = gradAscend(dataMat, labelMat)
    weights2, weights_array2 = stocGradAscent0(np.array(dataMat), labelMat)
    plotWeights(weights_array1, weights_array2)