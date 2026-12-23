from matplotlib.font_manager import FontProperties
from matplotlib import pyplot as plt
import numpy as np

from Exercise2 import load_data
from Exercise1 import adaBoost_train

def plotROC(predStrengths, classLabels):
    font = FontProperties(fname=r"c:\windows\fonts\simsun.ttc", size=14)
    cur, ySum = (1.0, 1.0), 0.0
    numPosClas = sum(np.array(classLabels) == 1.0)
    yStep = 1 / float(numPosClas)
    xStep = 1 / float(len(classLabels) - numPosClas)
    
    sortedIndicies = predStrengths.argsort()
    
    fig = plt.figure()
    fig.clf()
    ax = plt.subplot(111)
    for index in sortedIndicies.tolist()[0]:
        if classLabels[index] == 1.0: delX, delY = 0, yStep
        else:
            delX, delY = xStep, 0
            ySum += cur[1]
        ax.plot([cur[0], cur[0] - delX], [cur[1], cur[1] - delY], c='b')
        cur = (cur[0] - delX, cur[1] - delY)
    ax.plot([0, 1], [0, 1], 'b--')
    plt.title("ROC曲线", fontproperties=font)
    plt.xlabel("False Positive Rate", fontproperties=font)
    plt.ylabel("True Positive Rate", fontproperties=font)
    ax.axis([0, 1, 0, 1])
    print(f"AUC面积: {ySum * xStep:.3f}")
    plt.show()
    
if __name__ == "__main__":
    dataArr, labelArr = load_data("horseColicTraining.txt")
    weakClassArr, aggClassEst = adaBoost_train(dataArr, labelArr)
    plotROC(aggClassEst.T, labelArr)