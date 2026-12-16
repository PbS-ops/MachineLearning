from math import log

def createDataset():
  dataSet = [[0, 0, 0, 0, 'no'],         #数据集
            [0, 0, 0, 1, 'no'],
            [0, 1, 0, 1, 'yes'],
            [0, 1, 1, 0, 'yes'],
            [0, 0, 0, 0, 'no'],
            [1, 0, 0, 0, 'no'],
            [1, 0, 0, 1, 'no'],
            [1, 1, 1, 1, 'yes'],
            [1, 0, 1, 2, 'yes'],
            [1, 0, 1, 2, 'yes'],
            [2, 0, 1, 2, 'yes'],
            [2, 0, 1, 1, 'yes'],
            [2, 1, 0, 1, 'yes'],
            [2, 1, 0, 2, 'yes'],
            [2, 0, 0, 0, 'no']]
  labels = ['年龄', '有工作', '有自己的房子', '信贷情况']            #分类属性
  return dataSet, labels                #返回数据集和分类属性

def calcShannonEnt(dataSet):
  numEntries = len(dataSet)
  labelCounts = {}
  labelEnt = {}
  for data in dataSet: labelCounts[data[-1]] = labelCounts.get(data[-1], 0) + 1
  for key, value in labelCounts.items(): labelEnt[key] = -(float(value) / numEntries) * log(float(value) / numEntries, 2)
  return sum(labelEnt.values())

def splitDataset(dataset, axis, value):
  retDataset = []
  for data in dataset:
    if data[axis] == value:
      reducedData = data[:axis]
      reducedData.extend(data[axis + 1:])
      retDataset.append(reducedData)
  return retDataset

def chooseBestFeature(dataset):
  numFeatures = len(dataset[0]) - 1
  baseEntropy = calcShannonEnt(dataset)
  bestInfoGain = 0.0
  bestFeature = -1
  feature_num = {}
  for i in range(numFeatures):
    feature_num[i] = {}
    for data in dataset: feature_num[i][data[i]] = feature_num[i].get(data[i], 0) + 1
    infoGain = baseEntropy - sum([calcShannonEnt(splitDataset(dataset, i, key)) * value / len(dataset) for key, value in feature_num[i].items()])
    print(f"第{i}个特征的信息增益为: {infoGain:.3f}")
    if infoGain > bestInfoGain:
      bestInfoGain = infoGain
      bestFeature = i
  return bestFeature, bestInfoGain

if __name__ == '__main__':
  dataSet, labels = createDataset()
  bestFeature, bestInfoGain = chooseBestFeature(dataSet)
  print(f"最优特征索引: {bestFeature}, 信息增益: {bestInfoGain}")