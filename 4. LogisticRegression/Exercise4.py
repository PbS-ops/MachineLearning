from sklearn.linear_model import LogisticRegression
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "dataset"

def colicSklearn():
    frTrain = open(DATASET_PATH / 'horseColicTraining.txt')
    frTest = open(DATASET_PATH / 'horseColicTest.txt')
    trainSet, trainLabels, testSet, testLabels = [], [], [], []
    for line in frTrain.readlines():
        currLine = line.strip().split('\t')
        lineArr = []
        for i in range(len(currLine) - 1): lineArr.append(float(currLine[i]))
        trainSet.append(lineArr)
        trainLabels.append(float(currLine[-1]))
    for line in frTest.readlines():
        currLine = line.strip().split('\t')
        lineArr = []
        for i in range(len(currLine) - 1): lineArr.append(float(currLine[i]))
        testSet.append(lineArr)
        testLabels.append(float(currLine[-1]))
        
    classifier = LogisticRegression(solver="liblinear", max_iter=100).fit(trainSet, trainLabels)
    test_accuracy = classifier.score(testSet, testLabels)*100
    print(f'The accuracy of this test is: {test_accuracy:.2f}%')
    
    frTrain.close()
    frTest.close()
    
if __name__ == '__main__':
    colicSklearn()