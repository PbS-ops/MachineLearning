import numpy as np
import operator
import os
from sklearn.neighbors import KNeighborsClassifier as kNN

def img2vector(filename):
  returnVect = np.zeros((1, 1024))
  with open(filename) as fr:
    for i in range(32):
      lineStr = fr.readline()
      for j in range(32):
        returnVect[0, 32 * i + j] = int(lineStr[j])
  return returnVect

def handwritingClassTest():
  hwLabels = []
  trainingFiles = os.listdir(r'./knn/dataset/3.数字识别/trainingDigits')
  m = len(trainingFiles)
  trainMat = np.zeros((m, 1024))
  for file in trainingFiles:
    hwLabels.append(int(file.split('_')[0]))
    trainMat[trainingFiles.index(file), :] = img2vector(r'./knn/dataset/3.数字识别/trainingDigits/%s' % file)
  neigh = kNN(n_neighbors=3, algorithm='auto')
  neigh.fit(trainMat, hwLabels)
  
  testFiles = os.listdir(r'./knn/dataset/3.数字识别/testDigits')
  errorCount = 0.0
  mTest = len(testFiles)
  for file in testFiles:
    classNum = int(file.split('_')[0])
    vectorUnderTest = img2vector(r'./knn/dataset/3.数字识别/testDigits/%s' % file)
    pred = neigh.predict(vectorUnderTest)[0]
    print(f"\n测试样本: {file}, 实际类别: {classNum}, 预测类别: {pred}")
    if pred != classNum: errorCount += 1.0
  
  print(f"\n总共测试样本数量: {mTest}")
  print(f"\n错误分类数量: {errorCount}")
  print(f"\n错误率: {errorCount / float(mTest) * 100:.2f}%")
  print(f"\n正确率: {(1 - errorCount / float(mTest)) * 100:.2f}%")
  
if __name__ == '__main__':
  handwritingClassTest()
  