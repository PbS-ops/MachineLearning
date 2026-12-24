from matplotlib import pyplot as plt
import numpy as np
from pathlib import Path

DATASET_DIR = Path(__file__).parent.parent / "7. Regression-1" / "dataset"

def load_data(file):
    file_path = DATASET_DIR / file
    xArr, yArr = [], []
    with open(file_path) as f:
        for line in f.readlines():
            lineArr = []
            curArr = line.strip().split("\t")
            for i in range(len(curArr) - 1): lineArr.append(float(curArr[i]))
            xArr.append(lineArr)
            yArr.append(float(curArr[-1]))
    return np.array(xArr), np.array(yArr)

def ridge_regression(xMat, yMat, lam=.2):
    xTx = xMat.T @ xMat
    denom = xTx + np.eye(xMat.shape[1]) * lam
    if np.linalg.det(denom) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = np.linalg.inv(denom) @ (xMat.T @ yMat)
    return ws

def ridge_test(xArr, yArr):
    xArr, yArr = np.array(xArr), np.array(yArr)
    yMean = np.mean(yArr, axis=0)
    yMat = yArr - yMean
    xMeans = np.mean(xArr, axis=0)
    xVar = np.var(xArr, axis=0)
    xMat = (xArr - xMeans) / xVar
    numTestPts = 30
    wMat = np.zeros((numTestPts, xMat.shape[1]))
    for i in range(numTestPts):
        ws = ridge_regression(xMat, yMat, np.exp(i - 10))
        wMat[i, :] = ws.T
    return wMat

def plot_w_Mat():
    abX, abY = load_data("abalone.txt")
    ridgeWeights = ridge_test(abX, abY)
    
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(ridgeWeights)
    ax_title_text = ax.set_title("Ridge Regression Coefficients as a Function of Regularization Parameter")
    ax_xlabel_text = ax.set_xlabel("log(lambda)")
    ax_ylabel_text = ax.set_ylabel("Weights")
    plt.setp(ax_title_text, size = 10, weight = 'bold', color = 'red')
    plt.setp(ax_xlabel_text, size = 10, weight = 'bold', color = 'black')
    plt.setp(ax_ylabel_text, size = 10, weight = 'bold', color = 'black')
    plt.show()

if __name__ == "__main__":
    plot_w_Mat()