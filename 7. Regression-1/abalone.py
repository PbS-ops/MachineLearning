from pathlib import Path
import numpy as np

from Exercise1 import load_data, lwlrTest, stand_regression

DATASET_PATH = Path(__file__).parent / "dataset"

def rssError(yArr, yHatArr):
    return ((yArr - yHatArr) ** 2).sum()

if __name__ == "__main__":
    abX, abY = load_data("abalone.txt")
    print("训练集与测试集相同:局部加权线性回归,核k的大小对预测的影响:")
    yHat01 = lwlrTest(abX[0:99], abX[0:99], abY[0:99], 0.1)
    yHat1 = lwlrTest(abX[0:99], abX[0:99], abY[0:99], 1)
    yHat10 = lwlrTest(abX[0:99], abX[0:99], abY[0:99], 10)
    print(f"k=0.1时,误差为: {rssError(abY[0:99], yHat01.T)}\n" + 
          f"k=1.0时,误差为: {rssError(abY[0:99], yHat1.T)}\n" + 
          f"k=10.0时,误差为: {rssError(abY[0:99], yHat10.T)}\n")
    print("训练集与测试集不同:局部加权线性回归,核k的大小对预测的影响:")
    
    yHat01 = lwlrTest(abX[0:99], abX[100:199], abY[100:199], 0.1)
    yHat1 = lwlrTest(abX[0:99], abX[100:199], abY[100:199], 1)
    yHat10 = lwlrTest(abX[0:99], abX[100:199], abY[100:199], 10)
    print(f"k=0.1时,误差为: {rssError(abY[100:199], yHat01.T)}\n" +
          f"k=1.0时,误差为: {rssError(abY[100:199], yHat1.T)}\n" +
          f"k=10.0时,误差为: {rssError(abY[100:199], yHat10.T)}\n")
    
    print("训练集与测试集不同:简单的线性归回与k=1时的局部加权线性回归对比:")
    print(f"k=1时,误差大小为: {rssError(abY[100:199], yHat1.T)}")
    ws = stand_regression(abX[0:99], abY[0:99])
    yHat = np.array(abX[100:199]) @ ws
    print(f"简单线性回归时,误差大小为: {rssError(abY[100:199], yHat)}")