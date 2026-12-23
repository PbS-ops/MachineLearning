from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "dataset"

def load_data(filename):
    file_path = DATASET_PATH / filename
    xArr, yArr = [], []
    with open(file_path, 'r') as f:
        for line in f.readlines():
            lineArr = []
            curLine = line.strip().split('\t')
            for i in range(len(curLine) - 1): lineArr.append(float(curLine[i]))
            xArr.append(lineArr)
            yArr.append(float(curLine[-1]))
    return np.array(xArr), np.array(yArr)

def plot_data(xArr, yArr):
    xArr, yArr = load_data("ex0.txt")
    xcord, ycord = [], []
    for i in range(len(xArr)):
        xcord.append(xArr[i][1])
        ycord.append(yArr[i])
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(xcord, ycord, s=20, c = "blue", alpha=.5)
    plt.title("Data Visualization")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

def stand_regression(xArr, yArr):
    xMat, yMat = np.array(xArr), np.array(yArr).reshape(-1, 1)
    xTx = xMat.T @ xMat
    if np.linalg.det(xTx) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = np.linalg.inv(xTx) @ (xMat.T @ yMat)
    return ws

def plot_regression():
    xArr, yArr = load_data("ex0.txt")
    ws = stand_regression(xArr, yArr)
    xMat, yMat = np.array(xArr), np.array(yArr)
    order = np.argsort(xMat[:, 1], axis=0)
    xCopy = xMat[order]
    yHat = xCopy @ ws
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(xCopy[:, 1], yHat.ravel(), c='red')
    ax.scatter(xMat[:, 1].flatten(), yMat.flatten(), s=20, c='blue', alpha=.5)
    plt.title("Linear Regression Fit")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()
    
def lwlr(testPoint, xArr, yArr, k=1.0):
    xMat, yMat = np.array(xArr), np.array(yArr).reshape(-1, 1)
    m = xMat.shape[0]
    weights = np.eye(m)
    for i in range(m):
        diffMat = testPoint - xMat[i]
        weights[i, i] = np.exp(diffMat @ diffMat.T / (-2.0 * k**2))
    xTx = xMat.T @ (weights @ xMat)
    if np.linalg.det(xTx) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = np.linalg.inv(xTx) @ (xMat.T @ (weights @ yMat))
    return testPoint @ ws

def lwlrTest(testArr, xArr, yArr, k=1.0):
    m = testArr.shape[0]
    yHat = np.zeros(m)
    for i in range(m): yHat[i] = lwlr(testArr[i], xArr, yArr, k)
    return yHat

def plotlwlrRegression():
    xArr, yArr = load_data("ex0.txt")
    yHat1 = lwlrTest(xArr, xArr, yArr, 1.0)
    yHat2 = lwlrTest(xArr, xArr, yArr, 0.01)
    yHat3 = lwlrTest(xArr, xArr, yArr, 0.003)
    xMat, yMat = np.array(xArr), np.array(yArr)
    srtInd = xMat[:, 1].argsort(0)
    xSort = xMat[srtInd][:,:]
    fig, axs = plt.subplots(nrows=3, ncols=1, sharex=False, sharey=False, figsize=(10,8))
    axs[0].plot(xSort[:, 1], yHat1[srtInd], c = 'red')                        #绘制回归曲线
    axs[1].plot(xSort[:, 1], yHat2[srtInd], c = 'red')                        #绘制回归曲线
    axs[2].plot(xSort[:, 1], yHat3[srtInd], c = 'red')                        #绘制回归曲线
    axs[0].scatter(xMat[:,1].flatten(), yMat.flatten(), s = 20, c = 'blue', alpha = .5)                #绘制样本点
    axs[1].scatter(xMat[:,1].flatten(), yMat.flatten(), s = 20, c = 'blue', alpha = .5)                #绘制样本点
    axs[2].scatter(xMat[:,1].flatten(), yMat.flatten(), s = 20, c = 'blue', alpha = .5)                #绘制样本点
    #设置标题,x轴label,y轴label
    axs0_title_text = axs[0].set_title(u'局部加权回归曲线,k=1.0')
    axs1_title_text = axs[1].set_title(u'局部加权回归曲线,k=0.01')
    axs2_title_text = axs[2].set_title(u'局部加权回归曲线,k=0.003')
    plt.setp(axs0_title_text, size=8, weight='bold', color='red')  
    plt.setp(axs1_title_text, size=8, weight='bold', color='red')  
    plt.setp(axs2_title_text, size=8, weight='bold', color='red')  
    plt.xlabel('X')
    plt.show()

if __name__ == "__main__":
    """
    xArr, yArr = load_data("ex0.txt")
    plot_data(xArr, yArr)
    plot_regression()
    ws = stand_regression(xArr, yArr)
    yHat = np.array(xArr) @ ws
    print(f"Regression coefficients: {np.corrcoef(yHat.T, yArr)}")
    """
    plotlwlrRegression()