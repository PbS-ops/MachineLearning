import re
import os
import numpy as np
import random

EMAIL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'email')

def textParse(bigString):
  listOfTokens = re.split(r'\W+', bigString)    #根据非字母字符进行切分
  return [tok.lower() for tok in listOfTokens if len(tok) > 2]    #去掉长度小于3的字符串，并转化为小写

def createVocabList(dataset):
  vocabSet = set([])  #创建一个空的不重复列表
  for document in dataset: vocabSet = vocabSet | set(document) #取并集
  return list(vocabSet)

def setOfWords2Vec(vocabList, inputSet):
  returnVec = [0]*len(vocabList)   #创建一个其中所含元素都为0的向量
  for word in inputSet:
    if word in vocabList: returnVec[vocabList.index(word)] = 1    #如果词条存在于词汇表中，则置1
    else: print("the word: %s is not in my Vocabulary!" % word)
  return returnVec

def bagOfWords2VecMN(vocabList, inputSet):
  returnVec = [0]*len(vocabList)   #创建一个其中所含元素都为0的向量
  for word in inputSet:
    if word in vocabList: returnVec[vocabList.index(word)] += 1    #如果词条存在于词汇表中，则计数加1
  return returnVec

def trainNB0(trainMatrix, trainCategory):
  numTrainDocs = len(trainMatrix)    #计算训练的文档数目
  numWords = len(trainMatrix[0])      #计算每篇文档的词条数
  pAbusive = sum(trainCategory)/float(numTrainDocs)    #文档属于侮辱类的概率
  p0Num, p1Num = np.ones(numWords), np.ones(numWords)    #创建numpy.zeros数组，词条出现数初始化为1 ### Laplace平滑
  p0Denom, p1Denom = 2.0, 2.0    #分母初始化为2.0 ### Laplace平滑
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

def sampleTest():
  docList, classList, fullText = [], [], []
  for i in range(1, 26):
    with open(os.path.join(EMAIL_DIR, 'spam', f'{i}.txt'), encoding='utf-8', errors='ignore') as fr:
      wordList = textParse(fr.read())
      docList.append(wordList)
      fullText.extend(wordList)
      classList.append(1)    #标记垃圾邮件
    with open(os.path.join(EMAIL_DIR, 'ham', f'{i}.txt'), encoding='utf-8', errors='ignore') as fr:
      wordList = textParse(fr.read())
      docList.append(wordList)
      fullText.extend(wordList)
      classList.append(0)    #标记正常邮件
  vocabList = createVocabList(docList)    #创建词汇表
  trainSet, testSet = list(range(50)), []    #创建训练集和测试集
  for i in range(10):
    randIndex = int(random.uniform(0, len(trainSet)))
    testSet.append(trainSet[randIndex])
    del(trainSet[randIndex])    #从训练集中删除该元素
  trainMat, trainClasses = [], []
  for docIndex in trainSet:
    trainMat.append(setOfWords2Vec(vocabList, docList[docIndex]))
    trainClasses.append(classList[docIndex])
  p0V, p1V, pSpam = trainNB0(np.array(trainMat), np.array(trainClasses))    #训练朴素贝叶斯分类器
  errCount = 0
  for docIndex in testSet:
    wordVector = setOfWords2Vec(vocabList, docList[docIndex])
    if classifyNB(np.array(wordVector), p0V, p1V, pSpam) != classList[docIndex]:
      errCount += 1
      print("分类错误的测试集：", docList[docIndex])
  print('错误率：%.2f%%' % (errCount/len(testSet)*100))

if __name__ == '__main__':
  sampleTest()