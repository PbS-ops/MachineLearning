import matplotlib.pyplot as plt
import numpy as np
import random
from pathlib import Path

from svm_smo import load_dataset, clip_alpha
from Exercise2 import showData

DATASET_PATH = Path(__file__).parent / "dataset"

class optStruct:
    def __init__(self, dataMatIn, classLabels, C, toler, kTup):
        self.X = dataMatIn
        self.labelMat = classLabels
        self.C = C
        self.tol = toler
        self.m = dataMatIn.shape[0]
        self.alphas = np.zeros(self.m)
        self.b = 0
        self.eCache = np.zeros((self.m, 2))
        self.k = np.zeros((self.m, self.m))
        for i in range(self.m): self.k[:, i] = kernel_trans(self.X, self.X[i, :], kTup)

def kernel_trans(X, A, kTup):
    m, n = X.shape
    if kTup[0] == 'lin':
        K = X @ A
    elif kTup[0] == 'rbf':
        delta = X - A
        K = np.exp(-np.sum(delta ** 2, axis=1) / (2 * kTup[1] ** 2))
    else:
        raise NameError('Kernel type not recognized')
    return K

def calc_ek(oS, k):
    fXk = float(np.dot(oS.alphas * oS.labelMat, oS.k[:, k])) + oS.b
    return fXk - float(oS.labelMat[k])

def select_j(i, oS, Ei):
    maxK, maxDeltaE, Ej = -1, 0, 0
    oS.eCache[i] = [1, Ei]
    validEcacheList = np.nonzero(oS.eCache[:, 0])[0]
    if len(validEcacheList) > 1:
        for k in validEcacheList:
            if k == i: continue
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

def inner_l(i, oS):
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
        eta = 2.0 * oS.k[i, j] - oS.k[i, i] - oS.k[j, j]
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
        b1 = oS.b - Ei - oS.labelMat[i] * (oS.alphas[i] - alphaIold) * oS.k[i, i] - oS.labelMat[j] * (oS.alphas[j] - alphaJold) * oS.k[i, j]
        b2 = oS.b - Ej - oS.labelMat[i] * (oS.alphas[i] - alphaIold) * oS.k[i, j] - oS.labelMat[j] * (oS.alphas[j] - alphaJold) * oS.k[j, j]
        if 0 < oS.alphas[i] < oS.C: oS.b = b1
        elif 0 < oS.alphas[j] < oS.C: oS.b = b2
        else: oS.b = (b1 + b2) / 2.0
        return 1
    else:
        return 0

def smoP(dataMatIn, classLabels, C, toler, maxIter, kTup=('lin', 0)):
    oS = optStruct(np.array(dataMatIn), np.array(classLabels), C, toler, kTup)
    iter, entireSet, alphaPairsChanged = 0, True, 0
    while (iter < maxIter) and ((alphaPairsChanged > 0) or entireSet):
        alphaPairsChanged = 0
        if entireSet:
            for i in range(oS.m):
                alphaPairsChanged += inner_l(i, oS)
            iter += 1
        else:
            nonBoundIs = np.nonzero((oS.alphas > 0) & (oS.alphas < C))[0]
            for i in nonBoundIs:
                alphaPairsChanged += inner_l(i, oS)
            iter += 1
        if entireSet:
            entireSet = False
        elif alphaPairsChanged == 0:
            entireSet = True
        print(f"iteration number: {iter}")
    return oS.b, oS.alphas

def testRBF(k1=1.3):
    dataArr, labelArr = load_dataset(DATASET_PATH / "testSetRBF.txt")
    b, alphas = smoP(dataArr, labelArr, 200, 0.0001, 10000, ('rbf', k1))
    dataMat, labelMat = np.array(dataArr), np.array(labelArr)
    svInd = np.nonzero(alphas > 0)[0]
    sVs = dataMat[svInd]
    labelSV = labelMat[svInd]
    print(f"there are {sVs.shape[0]} Support Vectors")
    m, n = dataMat.shape
    errorCount = 0
    for i in range(m):
        kernelEval = kernel_trans(sVs, dataMat[i, :], ('rbf', k1))
        predict = float(np.dot(kernelEval, labelSV * alphas[svInd])) + b
        if np.sign(predict) != np.sign(labelMat[i]): errorCount += 1
    print(f"the training error rate is: {errorCount / m}")

    dataArr, labelArr = load_dataset(DATASET_PATH / "testSetRBF2.txt")
    errCount = 0
    dataMat, labelMat = np.array(dataArr), np.array(labelArr)
    m, n = dataMat.shape
    for i in range(m):
        kernelEval = kernel_trans(sVs, dataMat[i, :], ('rbf', k1))
        predict = float(np.dot(kernelEval, labelSV * alphas[svInd])) + b
        if np.sign(predict) != np.sign(labelMat[i]): errCount += 1
    print(f"the test error rate is: {errCount / m}")

if __name__ == "__main__":
    testRBF()
