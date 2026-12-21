import numpy as np
import operator
from pathlib import Path
from sklearn.svm import SVC

from svm_digits import img2vector

DATASET_DIR = Path(__file__).parent.parent / "1. knn" / "dataset" / "3.数字识别"

def handwriting_class_test():
    hwLabels = []
    trainingFileList = list((DATASET_DIR / "trainingDigits").iterdir())
    m = len(trainingFileList)
    trainingMat = np.zeros((m, 1024))
    for i, file in enumerate(trainingFileList):
        fileStr = file.stem
        classNumStr = int(fileStr.split('_')[0])
        hwLabels.append(classNumStr)
        trainingMat[i, :] = img2vector(file)
    clf = SVC(C=200, kernel='rbf')
    clf.fit(trainingMat, hwLabels)

    testFileList = list((DATASET_DIR / "testDigits").iterdir())
    errorCount = 0
    mTest = len(testFileList)
    for i, file in enumerate(testFileList):
        fileStr = file.stem
        classNumStr = int(fileStr.split('_')[0])
        vectorUnderTest = img2vector(file)
        classifierResult = clf.predict(vectorUnderTest.reshape(1, -1))
        if classifierResult[0] != classNumStr: errorCount += 1
    print(f"\nTotal number of errors: {errorCount}")
    print(f"\nTotal error rate: {errorCount / mTest}")

if __name__ == "__main__":
    handwriting_class_test()