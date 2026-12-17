import numpy as np

def loadDataset():
  postingList=[['my', 'dog', 'has', 'flea', 'problems', 'help', 'please'],                #切分的词条
                 ['maybe', 'not', 'take', 'him', 'to', 'dog', 'park', 'stupid'],
                 ['my', 'dalmation', 'is', 'so', 'cute', 'I', 'love', 'him'],
                 ['stop', 'posting', 'stupid', 'worthless', 'garbage'],
                 ['mr', 'licks', 'ate', 'my', 'steak', 'how', 'to', 'stop', 'him'],
                 ['quit', 'buying', 'worthless', 'dog', 'food', 'stupid']]
  classVec = [0,1,0,1,0,1]    #类别标签向量，1代表侮辱性文字，0代表正常言论
  return postingList,classVec

def setOfWords2Vec(vocabList, inputSet):
  returnVec = [0]*len(vocabList)   #创建一个其中所含元素都为0的向量
  for word in inputSet:         #遍历每个词条
    if word in vocabList: returnVec[vocabList.index(word)] = 1    #如果词条存在于词汇表中，则置1
    else: print("the word: %s is not in my Vocabulary!" % word)
  return returnVec

def createVocabList(dataset):
  vocabSet = set([])  #创建一个空的不重复列表
  for document in dataset:
    vocabSet = vocabSet | set(document) #取并集
  return list(vocabSet)

def trainNB0(trainMatrix, trainCategory):
  numTrainDocs = len(trainMatrix)    #计算训练的文档数目
  numWords = len(trainMatrix[0])      #计算每篇文档的词条数
  pAbusive = sum(trainCategory)/float(numTrainDocs)    #文档属于侮辱类的概率
  p0Num, p1Num = np.ones(numWords), np.ones(numWords)    #创建numpy.zeros数组，词条出现数初始化为1 ### Laplace平滑
  p0Denom, p1Denom = 2.0, 2.0    #分母初始化为0.0
  for i in range(numTrainDocs):
    if trainCategory[i] == 1:
      p1Num += trainMatrix[i]    #向量相加
      p1Denom += sum(trainMatrix[i])
    else:
      p0Num += trainMatrix[i]
      p0Denom += sum(trainMatrix[i])
  p1Vect = np.log(p1Num/p1Denom)    #相除
  p0Vect = np.log(p0Num/p0Denom)    #相除
  return p0Vect, p1Vect, pAbusive    #返回属于侮辱类的条件概率数组，属于非侮辱类的条件概率数组，文档属于侮辱类的概率

def classifyNB(vec2Classify, p0Vec, p1Vec, pClass1):
  p1 = np.sum(vec2Classify * p1Vec) + np.log(pClass1)
  p0 = np.sum(vec2Classify * p0Vec) + np.log(1.0 - pClass1)
  return 1 if p1 > p0 else 0    #返回比较大小的结果

def testingNB():
  listOposts, listClasses = loadDataset()    #创建实验样本
  myVocabList = createVocabList(listOposts)    #创建词汇表
  trainMat = []
  for postinDoc in listOposts: trainMat.append(setOfWords2Vec(myVocabList, postinDoc))    #将实验样本向量化
  p0V, p1V, pAb = trainNB0(np.array(trainMat), np.array(listClasses))    #训练朴素贝叶斯分类器
  
  testEntry = ['love', 'my', 'dalmation']    #测试样本1
  thisDoc = np.array(setOfWords2Vec(myVocabList, testEntry))    #测试样本向量化
  print(testEntry, 'classified as: ', classifyNB(thisDoc, p0V, p1V, pAb))    #打印分类结果
  
  testEntry = ['stupid', 'garbage']    #测试样本2
  thisDoc = np.array(setOfWords2Vec(myVocabList, testEntry))    #测试样本向量化
  print(testEntry, 'classified as: ', classifyNB(thisDoc, p0V, p1V, pAb))    #打印分类结果
  
if __name__ == '__main__':
  testingNB()