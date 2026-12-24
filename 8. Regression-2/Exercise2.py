import numpy as np
from matplotlib import pyplot as plt

from Exercise1 import load_data

def regularize(xMat, yMat):
    inxMat, inyMat = xMat.copy(), yMat.copy()
    yMean = np.mean(inyMat, axis=0)
    inyMat = inyMat - yMean
    inMeans = np.mean(inxMat, axis=0)
    inVar = np.var(inxMat, axis=0)
    inxMat = (inxMat - inMeans) / inVar
    return inxMat, inyMat

def rss_error(yArr, yHatArr):
    return ((yArr - yHatArr) ** 2).sum()

def stage_wise(xArr, yArr, eps=.01, numIt=100):
    xArr, yArr = np.array(xArr), np.array(yArr)
    xMat, yMat = regularize(xArr, yArr)
    _, n = xMat.shape
    returnMat = np.zeros((numIt, n))
    ws = np.zeros((n, 1))
    wsTest = ws.copy()
    wsMax = ws.copy()
    for i in range(numIt):
        lowestError = float("inf")
        for j in range(n):
            for sign in [-1, 1]:
                wsTest = ws.copy()
                wsTest[j] += eps * sign
                yTest = xMat @ wsTest
                rssE = rss_error(yMat, yTest)
                if rssE < lowestError:
                    lowestError = rssE
                    wsMax = wsTest
        ws = wsMax.copy()
        returnMat[i, :] = ws.T
    return returnMat

def plot_stage_wise():
    xArr, yArr = load_data("abalone.txt")
    returnMat = stage_wise(xArr, yArr, 0.01, 200)
    
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(returnMat)
    ax_title_text = ax.set_title(u'前向逐步回归:迭代次数与回归系数的关系')
    ax_xlabel_text = ax.set_xlabel(u'迭代次数')
    ax_ylabel_text = ax.set_ylabel(u'回归系数')
    plt.setp(ax_title_text, size = 15, weight = 'bold', color = 'red')
    plt.setp(ax_xlabel_text, size = 10, weight = 'bold', color = 'black')
    plt.setp(ax_ylabel_text, size = 10, weight = 'bold', color = 'black')
    plt.show()
    
if __name__ == "__main__":
    plot_stage_wise()