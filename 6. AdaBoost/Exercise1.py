from matplotlib import pyplot as plt
import numpy as np

def load_simple_data():
    dataMat = np.array([
        [1., 2.1],
        [ 1.5,  1.6],
        [ 1.3,  1. ],
        [ 1. ,  1. ],
        [ 2. ,  1. ]
    ])
    classLabels = [1.0, 1.0, -1.0, -1.0, 1.0]
    return dataMat, classLabels

def show_data(dataMat, classLabels):
    data_plus, data_minus = [], []
    for i in range(len(dataMat)):
        if classLabels[i] > 0: data_plus.append(dataMat[i])
        else: data_minus.append(dataMat[i])
    data_plus_np = np.array(data_plus)
    data_minus_np = np.array(data_minus)
    plt.scatter(data_plus_np[:, 0], data_plus_np[:, 1], s=30, alpha=0.7)
    plt.scatter(data_minus_np[:, 0], data_minus_np[:, 1], s=30, alpha=0.7)
    plt.show()
    
def stump_classi(dataMat, dimen, threshVal, threshIneq):
    retArray = np.ones((np.shape(dataMat)[0], 1))
    if threshIneq == 'lt': retArray[dataMat[:, dimen] <= threshVal] = -1.0
    else: retArray[dataMat[:, dimen] > threshVal] = -1.0
    return retArray

def build_stump(dataArr, classLabels, D):
    dataMat, labelMat = np.array(dataArr), np.array(classLabels).reshape(-1, 1)
    m, n = dataMat.shape
    numSteps, best_stump, best_classEst = 10.0, {}, np.zeros((m, 1))
    minError = float('inf')
    for i in range(n):
        rangeMin, rangeMax = dataMat[:, i].min(), dataMat[:, i].max()
        stepSize = (rangeMax - rangeMin) / numSteps
        for j in range(-1, int(numSteps) + 1):
            for inequal in ['lt', 'gt']:
                threshVal = (rangeMin + float(j) * stepSize)
                predictedVals = stump_classi(dataMat, i, threshVal, inequal)
                errArr = np.ones((m, 1))
                errArr[predictedVals == labelMat] = 0
                weightedError = D.T @ errArr
                print(f"split: dim {i}, thresh {threshVal:.2f}, thresh ineq: {inequal}, weighted error: {weightedError[0, 0]:.3f}")
                if weightedError < minError:
                    minError = weightedError
                    best_classEst = predictedVals.copy()
                    best_stump['dim'] = i
                    best_stump['thresh'] = threshVal
                    best_stump['ineq'] = inequal
    return best_stump, minError, best_classEst

def adaBoost_train(dataArr, classLabels, numIt=40):
    weakClassArr = []
    m = dataArr.shape[0]
    D = np.ones((m, 1)) / m
    aggClassEst = np.zeros((m, 1))
    for i in range(numIt):
        best_stump, error, classEst = build_stump(dataArr, classLabels, D)
        print(f"D: {D.T}")
        alpha = float(0.5 * np.log((1.0 - error) / max(error, 1e-16)))
        best_stump['alpha'] = alpha
        weakClassArr.append(best_stump)
        print(f"classEst: {classEst.T}")
        expon = np.multiply(-1 * alpha * np.array(classLabels).reshape(-1, 1), classEst)
        D = np.multiply(D, np.exp(expon))
        D = D / D.sum()
        aggClassEst += alpha * classEst
        print(f"aggClassEst: {aggClassEst.T}")
        aggregated_errors = np.multiply(np.sign(aggClassEst) != np.array(classLabels).reshape(-1, 1), np.ones((m, 1)))
        errorRate = aggregated_errors.sum() / m
        print(f"total error: {errorRate:.3f}\n")
        if errorRate == 0.0: break
    return weakClassArr, aggClassEst

def adaClassify(dataToClass, classifierArr):
    dataMatrix = np.array(dataToClass)
    m = dataMatrix.shape[0]
    aggClassEst = np.zeros((m, 1))
    for i in range(len(classifierArr)):
        classEst = stump_classi(dataMatrix, classifierArr[i]['dim'], classifierArr[i]['thresh'], classifierArr[i]['ineq'])
        aggClassEst += classifierArr[i]['alpha'] * classEst
        print(f"aggClassEst: {aggClassEst.T}")
    return np.sign(aggClassEst)

if __name__ == '__main__':
    dataMat, classLabels = load_simple_data()
    weakClassArr, aggClassEst = adaBoost_train(dataMat, classLabels)
    print(adaClassify([[0,0],[5,5]], weakClassArr))