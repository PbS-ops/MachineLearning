import numpy as np
import operator

def createDataset():
  group = np.array([
    ## [亲吻场景, 打斗场景]
    [108, 5], [115, 8], [5, 89], [101, 20]
  ])
  labels = ['爱情片', '爱情片', '动作片', '动作片']
  return group, labels

def classify0(inX, dataSet, labels, k):
  dataSetSize = dataSet.shape[0]
  diffMat = np.tile(inX, (dataSetSize, 1)) - dataSet
  sqDiffMat = diffMat ** 2
  sqDistances = sqDiffMat.sum(axis=1)
  distance = sqDistances ** 0.5
  sortedDistIndicies = distance.argsort()
  
  classCount = {}
  for i in range(k):
    label = labels[sortedDistIndicies[i]]
    classCount[label] = classCount.get(label, 0) + 1
  sortedClassCount = sorted(classCount.items(), key=operator.itemgetter(1), reverse=True)
  return sortedClassCount[0][0]

if __name__ == '__main__':
  group, labels = createDataset()
  test = [101, 20]
  test_class = classify0(test, group, labels, 3)
  print(f"测试样本 {test} 的分类结果为: {test_class}")