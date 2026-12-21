import matplotlib.pyplot as plt
import numpy as np
import random
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "dataset"

class optStruct:
    def __init__(self, dataMatIn, classLabels, C, toler):
        self.X = dataMatIn
        self.labelMat = classLabels
        self.C = C
        self.tol = toler
        self.m = np.shape(dataMatIn)[0]
        self.alphas = np.zeros(self.m)
        self.b = 0
        self.eCache = np.array(np.zeros((self.m, 2)))

def load_dataset(fileName):
    dataMat, labelMat = [], []
    with open(fileName) as fr:
        for line in fr.readlines():
            lineArr = line.strip().split('\t')
            dataMat.append([float(lineArr[0]), float(lineArr[1])])
            labelMat.append(float(lineArr[2]))
    return dataMat, labelMat

def calc_ek(oS, k):
    fXk = float(np.dot(oS.alphas * oS.labelMat, oS.X @ oS.X[k, :])) + oS.b
    Ek = fXk - float(oS.labelMat[k])
    return Ek

def select_j(i, oS, Ei):
    maxK, maxDeltaE, Ej = -1, 0, 0
    oS.eCache[i] = [1, Ei]
    validEcacheList = np.nonzero(oS.eCache[:, 0])[0]
    if len(validEcacheList) > 1:
        for k in validEcacheList:
            if k == i:
                continue
            Ek = calc_ek(oS, k)
            deltaE = abs(Ei - Ek)
            if deltaE > maxDeltaE:
                maxK = k
                maxDeltaE = deltaE
                Ej = Ek
        return maxK, Ej
    else:
        j = i
        while j == i:
            j = random.randint(0, oS.m - 1)
        Ej = calc_ek(oS, j)
    return j, Ej

def update_ek(oS, k):
    Ek = calc_ek(oS, k)
    oS.eCache[k] = [1, Ek]

def clip_alpha(aj, H, L):
    if aj > H: aj = H
    if aj < L: aj = L
    return aj

def inner_l(i ,oS):
    Ei = calc_ek(oS, i)
    if ((oS.labelMat[i] * Ei < -oS.tol) and (oS.alphas[i] < oS.C)) or ((oS.labelMat[i] * Ei > oS.tol) and (oS.alphas[i] > 0)):
        j, Ej = select_j(i, oS, Ei)
        alphaIold, alphaJold = oS.alphas[i], oS.alphas[j]
        if oS.labelMat[i] != oS.labelMat[j]:
            L = max(0, oS.alphas[j] - oS.alphas[i])
            H = min(oS.C, oS.C + oS.alphas[j] - oS.alphas[i])
        else:
            L = max(0, oS.alphas[j] + oS.alphas[i] - oS.C)
            H = min(oS.C, oS.alphas[j] + oS.alphas[i])
        if L == H:
            print("L==H")
            return 0
        eta = 2.0 * np.dot(oS.X[i, :], oS.X[j, :]) - np.dot(oS.X[i, :], oS.X[i, :]) - np.dot(oS.X[j, :], oS.X[j, :])
        if eta >= 0:
            print("eta>=0")
            return 0
        oS.alphas[j] -= oS.labelMat[j] * (Ei - Ej) / eta
        oS.alphas[j] = clip_alpha(oS.alphas[j], H, L)
        update_ek(oS, j)
        if abs(oS.alphas[j] - alphaJold) < 0.00001:
            print("The change is too small")
            return 0
        oS.alphas[i] += oS.labelMat[j] * oS.labelMat[i] * (alphaJold - oS.alphas[j])
        update_ek(oS, i)
        b1 = oS.b - Ei - oS.labelMat[i] * (oS.alphas[i] - alphaIold) * np.dot(oS.X[i, :], oS.X[i, :]) - oS.labelMat[j] * (oS.alphas[j] - alphaJold) * np.dot(oS.X[i, :], oS.X[j, :])
        b2 = oS.b - Ej - oS.labelMat[i] * (oS.alphas[i] - alphaIold) * np.dot(oS.X[i, :], oS.X[j, :]) - oS.labelMat[j] * (oS.alphas[j] - alphaJold) * np.dot(oS.X[j, :], oS.X[j, :])
        if 0 < oS.alphas[i] < oS.C: oS.b = b1
        elif 0 < oS.alphas[j] < oS.C: oS.b = b2
        else: oS.b = (b1 + b2) / 2.0
        return 1
    else:
        return 0

def smoP(dataMatIn, classLabels, C, toler, maxIter, kTup=('lin', 0)):
    oS = optStruct(np.array(dataMatIn), np.array(classLabels).transpose(), C, toler)
    iter, entireSet, alphaPairsChanged = 0, True, 0
    while (iter < maxIter) and ((alphaPairsChanged > 0) or entireSet):
        alphaPairsChanged = 0
        if entireSet:
            for i in range(oS.m):
                alphaPairsChanged += inner_l(i, oS)
                print(f"fullSet, iter: {iter} i:{i}, pairs changed {alphaPairsChanged}")
            iter += 1
        else:
            nonBoundIs = np.nonzero((oS.alphas > 0) & (oS.alphas < C))[0]
            for i in nonBoundIs:
                alphaPairsChanged += inner_l(i, oS)
                print(f"non-bound, iter: {iter} i:{i}, pairs changed {alphaPairsChanged}")
            iter += 1
        if entireSet: entireSet = False
        elif alphaPairsChanged == 0: entireSet = True
        print(f"iteration number: {iter}")
    return oS.b, oS.alphas

def show_classifier(dataMat, labelMat, w, b, alphas):
    dataPlus, dataMinus = [], []
    for i in range(len(dataMat)):
        if labelMat[i] > 0: dataPlus.append(dataMat[i])
        else: dataMinus.append(dataMat[i])
    dataPlusNp = np.array(dataPlus)
    dataMinusNp = np.array(dataMinus)
    plt.scatter(np.transpose(dataPlusNp)[0], np.transpose(dataPlusNp)[1], s=30, alpha=.7)
    plt.scatter(np.transpose(dataMinusNp)[0], np.transpose(dataMinusNp)[1], s=30, alpha=.7)
    x1, x2 = max(dataMat)[0], min(dataMat)[0]
    a1, a2 = w
    b = float(b)
    a1, a2 = float(a1), float(a2)
    y1, y2 = (-b - a1 * x1) / a2, (-b - a1 * x2) / a2
    plt.plot([x1, x2], [y1, y2])
    for i, alpha in enumerate(alphas):
        if abs(alpha) > 0:
            x, y = dataMat[i]
            plt.scatter([x], [y], s=150, c='none', alpha=0.7, linewidth=1.5, edgecolor='red')
    plt.show()

def calc_ws(alphas, dataArr, classLabels):
    X, labelMat = np.array(dataArr), np.array(classLabels)
    m, n = np.shape(X)
    w = np.zeros(n)
    for i in range(m):
        w += alphas[i] * labelMat[i] * X[i, :]
    return w

if __name__ == "__main__":
    file = DATASET_PATH / "testSet.txt"
    b, alphas = smoP(*load_dataset(file), 0.6, 0.001, 40)
    w = calc_ws(alphas, *load_dataset(file))
    show_classifier(*load_dataset(file), w, b, alphas)