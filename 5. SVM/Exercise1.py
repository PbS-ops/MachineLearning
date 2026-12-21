from pathlib import Path
import random

import numpy as np
from matplotlib import pyplot as plt

DATASET_PATH = Path(__file__).parent / "dataset"


def load_dataset(filename):
    file = DATASET_PATH / filename
    dataMat, labelMat = [], []
    with open(file) as fr:
        for line in fr:
            line = line.strip()
            if not line:
                continue
            lineArr = line.split('\t')
            dataMat.append([float(lineArr[0]), float(lineArr[1])])
            labelMat.append(float(lineArr[2]))
    return dataMat, labelMat


def show_dataset(dataMat, labelMat):
    data = np.asarray(dataMat, dtype=float)
    labels = np.asarray(labelMat, dtype=float).ravel()
    data_plus = data[labels > 0]
    data_minus = data[labels <= 0]
    plt.scatter(data_plus[:, 0], data_plus[:, 1], s=30, alpha=0.7)
    plt.scatter(data_minus[:, 0], data_minus[:, 1], s=30, alpha=0.7)
    plt.show()


def selectJrand(i, m):
    j = i
    while j == i:
        j = random.randrange(m)
    return j


def clipAlpha(aj, H, L):
    if aj > H:
        aj = H
    if L > aj:
        aj = L
    return aj


def smoSimple(dataMatIn, classLabels, C, toler, maxIter):
    # 转换为 numpy 数组存储
    dataMatrix = np.asarray(dataMatIn, dtype=float)          # (m, n)
    labelMat = np.asarray(classLabels, dtype=float).ravel()  # (m,)
    # 初始化b参数，统计dataMatrix的维度
    b = 0.0
    m = dataMatrix.shape[0]
    # 初始化alpha参数，设为0
    alphas = np.zeros(m)
    # 初始化迭代次数
    iter_num = 0
    # 最多迭代maxIter次
    while iter_num < maxIter:
        alphaPairsChanged = 0
        for i in range(m):
            # 步骤1：计算误差Ei
            fXi = float(np.dot(alphas * labelMat, dataMatrix @ dataMatrix[i])) + b
            Ei = fXi - labelMat[i]
            # 优化alpha，设定一定的容错率
            if ((labelMat[i] * Ei < -toler) and (alphas[i] < C)) or \
               ((labelMat[i] * Ei > toler) and (alphas[i] > 0)):
                # 随机选择另一个与alpha_i成对优化的alpha_j
                j = selectJrand(i, m)
                # 步骤1：计算误差Ej
                fXj = float(np.dot(alphas * labelMat, dataMatrix @ dataMatrix[j])) + b
                Ej = fXj - labelMat[j]
                # 保存更新前的alpha值
                alphaIold = alphas[i]
                alphaJold = alphas[j]
                # 步骤2：计算上下界L和H
                if labelMat[i] != labelMat[j]:
                    L = max(0, alphas[j] - alphas[i])
                    H = min(C, C + alphas[j] - alphas[i])
                else:
                    L = max(0, alphas[j] + alphas[i] - C)
                    H = min(C, alphas[j] + alphas[i])
                if L == H:
                    print("L==H")
                    continue
                # 步骤3：计算eta
                eta = (2.0 * np.dot(dataMatrix[i], dataMatrix[j])
                       - np.dot(dataMatrix[i], dataMatrix[i])
                       - np.dot(dataMatrix[j], dataMatrix[j]))
                if eta >= 0:
                    print("eta>=0")
                    continue
                # 步骤4：更新alpha_j
                alphas[j] -= labelMat[j] * (Ei - Ej) / eta
                # 步骤5：修剪alpha_j
                alphas[j] = clipAlpha(alphas[j], H, L)
                if abs(alphas[j] - alphaJold) < 0.00001:
                    print("alpha_j变化太小")
                    continue
                # 步骤6：更新alpha_i
                alphas[i] += labelMat[j] * labelMat[i] * (alphaJold - alphas[j])
                # 步骤7：更新b_1和b_2
                b1 = (b - Ei
                      - labelMat[i] * (alphas[i] - alphaIold) * np.dot(dataMatrix[i], dataMatrix[i])
                      - labelMat[j] * (alphas[j] - alphaJold) * np.dot(dataMatrix[i], dataMatrix[j]))
                b2 = (b - Ej
                      - labelMat[i] * (alphas[i] - alphaIold) * np.dot(dataMatrix[i], dataMatrix[j])
                      - labelMat[j] * (alphas[j] - alphaJold) * np.dot(dataMatrix[j], dataMatrix[j]))
                # 步骤8：根据b_1和b_2更新b
                if (0 < alphas[i]) and (C > alphas[i]):
                    b = b1
                elif (0 < alphas[j]) and (C > alphas[j]):
                    b = b2
                else:
                    b = (b1 + b2) / 2.0
                # 统计优化次数
                alphaPairsChanged += 1
                # 打印统计信息
                print("第%d次迭代 样本:%d, alpha优化次数:%d" % (iter_num, i, alphaPairsChanged))
        # 更新迭代次数
        if alphaPairsChanged == 0:
            iter_num += 1
        else:
            iter_num = 0
        print("迭代次数: %d" % iter_num)
    return b, alphas


def showClassifer(dataMat, labelMat, w, b, alphas):
    data = np.asarray(dataMat, dtype=float)
    labels = np.asarray(labelMat, dtype=float).ravel()
    alphas = np.asarray(alphas, dtype=float).ravel()
    # 绘制样本点
    data_plus = data[labels > 0]     # 正样本
    data_minus = data[labels <= 0]   # 负样本
    plt.scatter(data_plus[:, 0], data_plus[:, 1], s=30, alpha=0.7)    # 正样本散点图
    plt.scatter(data_minus[:, 0], data_minus[:, 1], s=30, alpha=0.7)  # 负样本散点图
    # 绘制直线
    a1, a2 = float(w[0]), float(w[1])
    b = float(b)
    x1, x2 = data[:, 0].max(), data[:, 0].min()
    if a2 != 0:
        y1, y2 = (-b - a1 * x1) / a2, (-b - a1 * x2) / a2
        plt.plot([x1, x2], [y1, y2])
    else:
        plt.axvline(-b / a1)
    # 找出支持向量点
    for i, alpha in enumerate(alphas):
        if alpha > 0:
            x, y = data[i]
            plt.scatter([x], [y], s=150, c='none', alpha=0.7, linewidth=1.5, edgecolor='red')
    plt.show()


def get_w(dataMat, labelMat, alphas):
    data = np.asarray(dataMat, dtype=float)
    labels = np.asarray(labelMat, dtype=float).ravel()
    alphas = np.asarray(alphas, dtype=float).ravel()
    w = (labels[:, None] * data).T @ alphas
    return w.tolist()


if __name__ == "__main__":
    dataMat, labelMat = load_dataset('testSet.txt')
    b, alphas = smoSimple(dataMat, labelMat, 0.6, 0.001, 40)
    w = get_w(dataMat, labelMat, alphas)
    showClassifer(dataMat, labelMat, w, b, alphas)
