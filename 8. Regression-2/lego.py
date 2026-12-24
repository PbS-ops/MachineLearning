from bs4 import BeautifulSoup
import numpy as np
import random

def scrape_page(retX, retY, inFile, yr, numPce, origPrc):
    with open(inFile, encoding='utf-8') as f: html = f.read()
    soup = BeautifulSoup(html)
    i = 1
    currentRow = soup.find_all('table', r=f"{i}")
    while(len(currentRow) != 0):
        currentRow = soup.find_all('table', r=f"{i}")
        title = currentRow[0].find_all('a')[1].text
        lwr_title = title.lower()
        if (lwr_title.find('new') > -1) or (lwr_title.find('nisb') > -1): newFlag = 1.0
        else: newFlag = 0.0
        soldUnicode = currentRow[0].find_all('td')[3].find_all('span')
        
        if len(soldUnicode) == 0: print("soldUnicode length == 0"); break
        else:
            soldPrice = currentRow[0].find_all('td')[4]
            priceStr = soldPrice.text
            priceStr = priceStr.replace('$', '').replace(',', '')
            if len(soldPrice) > 1: priceStr = priceStr.replace('Free shipping', '')
            sellingPrice = float(priceStr)
            if sellingPrice > origPrc * 0.5:
                print(f"{yr}\t{numPce}\t{origPrc}\t{sellingPrice}\t{newFlag}")
                retX.append([yr, numPce, newFlag, origPrc])
                retY.append(sellingPrice)
        i += 1
        currentRow = soup.find_all('table', r=f"{i}")

def set_data_collect(retX, retY):
    scrape_page(retX, retY, './8. Regression-2/lego/lego8288.html', 2006, 800, 49.99)                #2006年的乐高8288,部件数目800,原价49.99
    scrape_page(retX, retY, './8. Regression-2/lego/lego10030.html', 2002, 3096, 269.99)                #2002年的乐高10030,部件数目3096,原价269.99
    scrape_page(retX, retY, './8. Regression-2/lego/lego10179.html', 2007, 5195, 499.99)                #2007年的乐高10179,部件数目5195,原价499.99
    scrape_page(retX, retY, './8. Regression-2/lego/lego10181.html', 2007, 3428, 199.99)                #2007年的乐高10181,部件数目3428,原价199.99
    scrape_page(retX, retY, './8. Regression-2/lego/lego10189.html', 2008, 5922, 299.99)                #2008年的乐高10189,部件数目5922,原价299.99
    scrape_page(retX, retY, './8. Regression-2/lego/lego10196.html', 2009, 3263, 249.99)                #2009年的乐高10196,部件数目3263,原价249.99

def regularize(xMat, yMat):
    inxMat, inyMat = xMat.copy(), yMat.copy()
    yMean = np.mean(inyMat, 0)
    inyMat = inyMat - yMean
    inMeans = np.mean(inxMat, 0)
    inVar = np.var(inxMat, 0)
    print(f"means: {inMeans}\nvars: {inVar}")
    inxMat = (inxMat - inMeans) / inVar
    return inxMat, inyMat

def rss_error(yArr, yHatArr):
    return ((yArr - yHatArr) ** 2).sum()

def stand_regression(xArr, yArr):
    xMat, yMat = xArr.reshape(len(xArr), -1), yArr.reshape(-1, 1)
    xTx = xMat.T @ xMat
    if np.linalg.det(xTx) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = np.linalg.inv(xTx) @ (xMat.T @ yMat)
    return ws

def ridge_regression(xMat, yMat, lam=0.2):
    xTx = xMat.T @ xMat
    denom = xTx + np.eye(xMat.shape[1]) * lam
    if np.linalg.det(denom) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = np.linalg.inv(denom) @ (xMat.T @ yMat)
    return ws

def cross_validation(xArr, yArr, numVal=10):
    m = len(yArr)
    index_list = np.arange(m)
    error_mat = np.zeros((numVal, 30))
    for i in range(numVal):
        trainX, trainY, testX, testY = [], [], [], []
        random.shuffle(index_list)
        for j in range(m):
            if j < m * 0.9:
                trainX.append(xArr[index_list[j]])
                trainY.append(yArr[index_list[j]])
            else:
                testX.append(xArr[index_list[j]])
                testY.append(yArr[index_list[j]])
        wMat = ridge_test(trainX, trainY)
        for k in range(30):
            matTestX, matTrainX = np.array(testX), np.array(trainX)
            meanTrain = np.mean(matTrainX, 0)
            varTrain = np.var(matTrainX, 0)
            matTestX = (matTestX - meanTrain) / varTrain
            yEst = matTestX @ wMat[k, :].T + np.mean(trainY)
            error_mat[i, k] = rss_error(np.array(testY), yEst)
    mean_errors = np.mean(error_mat, 0)
    min_mean = float(min(mean_errors))
    best_weights = wMat[np.nonzero(mean_errors == min_mean)]
    xMat, yMat = np.array(xArr), np.array(yArr)
    xMat, yMat = xMat.reshape(len(xMat), -1), yMat.reshape(-1, 1)
    meanX, varX = np.mean(xMat, 0), np.var(xMat, 0)
    unReg = best_weights / varX
    print(f"the best model from Ridge Regression is:\n{unReg}\nwith constant term: {float(-1 * np.sum(np.multiply(meanX, unReg)) + np.mean(yMat))}")

def ridge_test(xArr, yArr):
    xArr, yArr = np.array(xArr), np.array(yArr)
    xMat, yMat = xArr.reshape(len(xArr), -1), yArr.reshape(-1, 1)
    yMean = np.mean(yMat, axis = 0)                        #行与行操作，求均值
    yMat = yMat - yMean                                    #数据减去均值
    xMeans = np.mean(xMat, axis = 0)                    #行与行操作，求均值
    xVar = np.var(xMat, axis = 0)                        #行与行操作，求方差
    xMat = (xMat - xMeans) / xVar                        #数据减去均值除以方差实现标准化
    numTestPts = 30                                        #30个不同的lambda测试
    wMat = np.zeros((numTestPts, np.shape(xMat)[1]))    #初始回归系数矩阵
    for i in range(numTestPts):                            #改变lambda计算回归系数
        ws = ridge_regression(xMat, yMat, np.exp(i - 10))    #lambda以e的指数变化，最初是一个非常小的数，
        wMat[i, :] = ws.T                                 #计算回归系数矩阵
    return wMat

def use_stand_regression():
    lgX, lgY = [], []
    set_data_collect(lgX, lgY)
    lgX, lgY = np.array(lgX), np.array(lgY)
    data_num, feature_num = lgX.shape
    lgX1 = np.ones((data_num, feature_num + 1))
    lgX1[:, 1:5] = lgX
    ws = stand_regression(lgX1, lgY).flatten()
    print("%f%+f*年份%+f*部件数目%+f*是否全新%+f*原价" % (ws[0], ws[1], ws[2], ws[3], ws[4]))

if __name__ == '__main__':
    lgX, lgY = [], []
    set_data_collect(lgX, lgY)
    # use_stand_regression()
    cross_validation(np.array(lgX), np.array(lgY), 10)
    print(ridge_test(np.array(lgX), np.array(lgY)))