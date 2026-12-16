from ShannonEntropy import createDataset, calcShannonEnt, splitDataset, chooseBestFeature
import operator
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import pickle

def majorityCnt(classList):
  classCount = {}
  for vote in classList: classCount[vote] = classCount.get(vote, 0) + 1
  sortedClassCount = sorted(classCount.items(), key=operator.itemgetter(1), reverse=True)
  return sortedClassCount[0][0]

def createTree(dataset, labels, featLabels):
  classList = [example[-1] for example in dataset]
  if classList.count(classList[0]) == len(classList): return classList[0]
  if len(dataset[0]) == 1: return majorityCnt(classList)
  bestFeat, _ = chooseBestFeature(dataset)
  bestFeatLabel = labels[bestFeat]
  featLabels.append(bestFeatLabel)
  myTree = {bestFeatLabel: {}}
  del(labels[bestFeat])
  featValues = [example[bestFeat] for example in dataset]
  uniqueVals = set(featValues)
  for value in uniqueVals:
    subLabels = labels[:]
    myTree[bestFeatLabel][value] = createTree(splitDataset(dataset, bestFeat, value), subLabels, featLabels)
  return myTree

def getNumLeafs(myTree):
  numLeafs = 0
  firstStr = next(iter(myTree))
  secondDict = myTree[firstStr]
  for key in secondDict:
    if isinstance(secondDict[key], dict): numLeafs += getNumLeafs(secondDict[key])
    else: numLeafs += 1
  return numLeafs

def getTreeDepth(myTree):
  maxDepth = 0
  firstStr = next(iter(myTree))
  secondDict = myTree[firstStr]
  for key in secondDict:
    if isinstance(secondDict[key], dict): maxDepth += getTreeDepth(secondDict[key]) + 1
    else: maxDepth += 1
  return maxDepth

def createPlot(inTree):
  fig = plt.figure(1, facecolor='white')
  fig.clf()
  axprops = dict(xticks=[], yticks=[])
  createPlot.ax1 = plt.subplot(111, frameon=False, **axprops) #去掉x、y轴
  plotTree.totalW = float(getNumLeafs(inTree))      #获取决策树叶结点数目
  plotTree.totalD = float(getTreeDepth(inTree))     #获取决策树层数
  plotTree.xOff = -0.5/plotTree.totalW; plotTree.yOff = 1.0;      #x偏移
  plotTree(inTree, (0.5,1.0), '')     #绘制决策树
  plt.show()

def plotNode(nodeTxt, centerPt, parentPt, nodeType):
  arrow_args = dict(arrowstyle="<-")
  font = FontProperties(family="SimHei", size=12)
  createPlot.ax1.annotate(nodeTxt, xy=parentPt,  xycoords='axes fraction',    #绘制结点
        xytext=centerPt, textcoords='axes fraction',
        va="center", ha="center", bbox=nodeType, arrowprops=arrow_args, fontproperties=font)

def plotMidText(cntrPt, parentPt, txtString):
  xMid = (parentPt[0]-cntrPt[0])/2.0 + cntrPt[0]   #计算标注位置                   
  yMid = (parentPt[1]-cntrPt[1])/2.0 + cntrPt[1]
  createPlot.ax1.text(xMid, yMid, txtString, va="center", ha="center", rotation=30)

def plotTree(myTree, parentPt, nodeTxt):
  decisionNode = dict(boxstyle="sawtooth", fc="0.8")                                        #设置结点格式
  leafNode = dict(boxstyle="round4", fc="0.8")                                            #设置叶结点格式
  numLeafs = getNumLeafs(myTree)                                                          #获取决策树叶结点数目，决定了树的宽度
  depth = getTreeDepth(myTree)                                                            #获取决策树层数
  firstStr = next(iter(myTree))                                                            #下个字典                                                 
  cntrPt = (plotTree.xOff + (1.0 + float(numLeafs))/2.0/plotTree.totalW, plotTree.yOff)    #中心位置
  plotMidText(cntrPt, parentPt, nodeTxt)                                                    #标注有向边属性值
  plotNode(firstStr, cntrPt, parentPt, decisionNode)                                        #绘制结点
  secondDict = myTree[firstStr]                                                            #下一个字典，也就是继续绘制子结点
  plotTree.yOff = plotTree.yOff - 1.0/plotTree.totalD                                        #y偏移
  for key in secondDict.keys():                               
      if type(secondDict[key]).__name__=='dict':                                            #测试该结点是否为字典，如果不是字典，代表此结点为叶子结点
          plotTree(secondDict[key],cntrPt,str(key))                                        #不是叶结点，递归调用继续绘制
      else:                                                                                #如果是叶结点，绘制叶结点，并标注有向边属性值                                             
          plotTree.xOff = plotTree.xOff + 1.0/plotTree.totalW
          plotNode(secondDict[key], (plotTree.xOff, plotTree.yOff), cntrPt, leafNode)
          plotMidText((plotTree.xOff, plotTree.yOff), cntrPt, str(key))
  plotTree.yOff = plotTree.yOff + 1.0/plotTree.totalD

def classify(inputTree, featLabels, testVec):
  firstStr = next(iter(inputTree))
  secondDict = inputTree[firstStr]
  featIndex = featLabels.index(firstStr)
  for key in secondDict.keys():
    if testVec[featIndex] == key:
      if isinstance(secondDict[key], dict): return classify(secondDict[key], featLabels, testVec)
      else: classLabel = secondDict[key]
  return classLabel

def storeTree(inputTree, filename):
  with open(filename, 'wb') as fw:
    pickle.dump(inputTree, fw)

def loadTree(filename):
  with open(filename, 'rb') as fr:
    return pickle.load(fr)

if __name__ == '__main__':
  dataSet, labels = createDataset()
  featLabels = []
  myTree = createTree(dataSet, labels, featLabels)
  print(myTree)
  testVec = [0,1]
  result = classify(myTree, featLabels, testVec)
  if result == 'yes':
      print('放贷')
  if result == 'no':
      print('不放贷')