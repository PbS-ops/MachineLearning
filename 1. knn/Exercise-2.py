import numpy as np
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import operator

def parse_data(file_path):
  with open(file_path, 'r') as file:
    lines = file.readlines()
    features = []
    labels = []
    for line in lines:
      line = line.strip().split('\t')
      features.append([float(x) for x in line[:-1]])
      labels.append(line[-1])
  assert len(features) == len(labels), "Features and labels must have the same length."
  features = np.array(features)
  return features, labels

def showData(dataMat, labels):
  font = FontProperties(family="Times New Roman", size=12)
  fig, axs = plt.subplots(nrows=2, ncols=2,sharex=False, sharey=False, figsize=(13,8))
  
  num_labels = len(labels)
  label_colors = []
  for label in labels:
    label_colors.append('black' if label == 'didntLike' else ('orange' if label == 'smallDoses' else 'red'))
  
  # Plotting the first scatter plot, which is Flight miles per year vs. Percentage of time spent playing video games
  axs[0][0].scatter(x=dataMat[:,0], y=dataMat[:,1], color=label_colors,s=15, alpha=.5)
  axs0_title_text = axs[0][0].set_title('Flight miles per year vs. Percentage of time spent playing video games', fontproperties=font)
  axs0_xlabel_text = axs[0][0].set_xlabel('Flight miles per year', fontproperties=font)
  axs0_ylabel_text = axs[0][0].set_ylabel('Percentage of time spent playing video games', fontproperties=font)
  plt.setp(axs0_title_text, size=9, weight='bold', color='red')
  plt.setp(axs0_xlabel_text, size=7, weight='bold', color='black')
  plt.setp(axs0_ylabel_text, size=7, weight='bold', color='black')
  
  # Plotting the second scatter plot, which is Flight miles per year vs. Liters of ice cream consumed per week
  axs[0][1].scatter(x=dataMat[:,0], y=dataMat[:,2], color=label_colors,s=15, alpha=.5)
  axs1_title_text = axs[0][1].set_title('Flight miles per year vs. Liters of ice cream consumed per week', fontproperties=font)
  axs1_xlabel_text = axs[0][1].set_xlabel('Flight miles per year', fontproperties=font)
  axs1_ylabel_text = axs[0][1].set_ylabel('Liters of ice cream consumed per week', fontproperties=font)
  plt.setp(axs1_title_text, size=9, weight='bold', color='red')
  plt.setp(axs1_xlabel_text, size=7, weight='bold', color='black')
  plt.setp(axs1_ylabel_text, size=7, weight='bold', color='black')
  
  # Plotting the third scatter plot, which is Percentage of time spent playing video games vs. Liters of ice cream consumed per week
  axs[1][0].scatter(x=dataMat[:,1], y=dataMat[:,2], color=label_colors,s=15, alpha=.5)
  axs2_title_text = axs[1][0].set_title('Percentage of time spent playing video games vs. Liters of ice cream consumed per week', fontproperties=font)
  axs2_xlabel_text = axs[1][0].set_xlabel('Percentage of time spent playing video games', fontproperties=font)
  axs2_ylabel_text = axs[1][0].set_ylabel('Liters of ice cream consumed per week', fontproperties=font)
  plt.setp(axs2_title_text, size=9, weight='bold', color='red')
  plt.setp(axs2_xlabel_text, size=7, weight='bold', color='black')
  plt.setp(axs2_ylabel_text, size=7, weight='bold', color='black')
  
  didntLike = mlines.Line2D([], [], color='black', marker='.', markersize=6, label='didntLike')
  smallDoses = mlines.Line2D([], [], color='orange', marker='.', markersize=6, label='smallDoses')
  largeDoses = mlines.Line2D([], [], color='red', marker='.', markersize=6, label='largeDoses')
  
  axs[0][0].legend(handles=[didntLike, smallDoses, largeDoses])
  axs[0][1].legend(handles=[didntLike, smallDoses, largeDoses])
  axs[1][0].legend(handles=[didntLike, smallDoses, largeDoses])
  
  plt.show()
  
def autoNorm(dataMat):
  minVals = dataMat.min(0)
  maxVals = dataMat.max(0)
  ranges = maxVals - minVals
  normDataSet = np.zeros(np.shape(dataMat))
  m = dataMat.shape[0]
  normDataSet = dataMat - np.tile(minVals, (m, 1))
  normDataSet = normDataSet / np.tile(ranges, (m, 1))
  return normDataSet, ranges, minVals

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

def datingClassTest(ratio=0.1):
  file_path = r'./knn/dataset/2.海伦约会/datingTestSet.txt'
  features, labels = parse_data(file_path)
  showData(features, labels)
  features, _, _ = autoNorm(features)
  
  m = features.shape[0]
  test_size = int(m * ratio)
  err_count = 0.0
  right_count = 0.0
  
  train_indices = np.random.choice(m, m - test_size, replace=False)
  test_indices = np.setdiff1d(np.arange(m), train_indices)
  
  train_features, train_labels = features[train_indices], [labels[i] for i in train_indices]
  test_features, test_labels = features[test_indices], [labels[i] for i in test_indices]
  
  print(f"测试样本数量: {test_size}")
  for i in range(test_size):
    classifier_result = classify0(test_features[i], train_features, train_labels, 3)
    print(f"分类结果: {classifier_result}, 实际类别: {test_labels[i]}")
    if classifier_result != test_labels[i]: err_count += 1.0
    else: right_count += 1.0
  
  print(f"正确分类数量: {right_count}")
  print(f"错误分类数量: {err_count}")
  print(f"准确率: {right_count / test_size * 100:.2f}%")
  
def classifyPerson():
  resultList = ['讨厌', '有些喜欢', '非常喜欢']
  
  percentTats = float(input("玩视频游戏所耗时间百分比: "))
  ffMiles = float(input("每年获得的飞行常客里程数: "))
  iceCream = float(input("每周消费的冰淇淋公升数: "))
  
  file_path = r'./knn/dataset/2.海伦约会/datingTestSet.txt'
  features, labels = parse_data(file_path)
  features, ranges, minVals = autoNorm(features)
  inArr = np.array([ffMiles, percentTats, iceCream])
  normInArr = (inArr - minVals) / ranges
  classifierResult = classify0(normInArr, features, labels, 3)
  print(f"你可能对海伦: {resultList[['didntLike', 'smallDoses', 'largeDoses'].index(classifierResult)]}")

if __name__ == '__main__':
  datingClassTest()
  classifyPerson()