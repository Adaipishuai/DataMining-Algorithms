#导入模块
import operator
from math import log
from collections import Counter
#创建数据集
def createDataSet():

    dataSet = [[1, 1, 'yes'],
               [1, 1, 'yes'],
               [1, 0, 'no'],
               [0, 1, 'no'],
               [0, 1, 'no']]
    labels = ['no surfacing', 'flippers']
    return dataSet, labels#返回列表

#计算香农熵
def calcShannonEnt(dataSet):

    numEntries = len(dataSet)
    labelCounts = {}
    for featVec in dataSet: 
        currentLabel = featVec[-1]
        if currentLabel not in labelCounts.keys():    
            labelCounts[currentLabel] = 0             
        labelCounts[currentLabel] += 1               

    shannonEnt = 0.0
    for key in labelCounts:
        prob = float(labelCounts[key])/numEntries
        shannonEnt -= prob * log(prob, 2)
        
    return shannonEnt#熵越小越好

#按照某个特征值分划分数据集
def splitDataSet(dataSet, index, value):

    retDataSet = []
    for featVec in dataSet: 
        if featVec[index] == value:
            reducedFeatVec = featVec[:index]  
            reducedFeatVec.extend(featVec[index+1:]) 
            retDataSet.append(reducedFeatVec)        
    return retDataSet#返回分割后的数据集

#选择最佳特征值划分数据集
def chooseBestFeatureToSplit(dataSet):
    
    # 计算数据集中特征的数量，并初始化信息增益和最佳特征变量
    numFeatures = len(dataSet[0]) - 1
    baseEntropy = calcShannonEnt(dataSet)
    bestInfoGain, bestFeature = 0.0, -1
    
    for i in range(numFeatures):
        featList = [example[i] for example in dataSet]
        uniqueVals = set(featList)  
        newEntropy = 0.0
        
        for value in uniqueVals:
            subDataSet = splitDataSet(dataSet, i, value) 
            prob = len(subDataSet)/float(len(dataSet))
            newEntropy += prob * calcShannonEnt(subDataSet)  
        
        infoGain = baseEntropy - newEntropy   
        print('infoGain=', infoGain, 'bestFeature=', i, baseEntropy, newEntropy)
        if (infoGain > bestInfoGain):
            bestInfoGain = infoGain
            bestFeature = i
    return bestFeature#返回最佳特征变量的索引

# 返回列表中出现频率最高的元素
def majorityCnt(classList):
   
    classCount = {}
    # 统计每个元素出现的次数
    for vote in classList:
        if vote not in classCount.keys():
            classCount[vote] = 0
        classCount[vote] += 1
    
    # 根据出现次数对元素进行排序
    sortedClassCount = sorted(classCount.iteritems(), key=operator.itemgetter(1), reverse=True)
    
    # 返回出现频率最高的元素
    return sortedClassCount[0][0]

# 创建决策树
def createTree(dataSet, labels):
    #提取类别，列表形式
    classList = [example[-1] for example in dataSet]
    
    if classList.count(classList[0]) == len(classList):
        return classList[0]
    
    if len(dataSet[0]) == 1:
        return majorityCnt(classList)
    # 选择最佳特征分裂
    bestFeat = chooseBestFeatureToSplit(dataSet)
    bestFeatLabel = labels[bestFeat]
    myTree = {bestFeatLabel: {}}
    del(labels[bestFeat])
    
    # 递归创建决策树，直到所有类别都属于同一类别
    featValues = [example[bestFeat] for example in dataSet]
    uniqueVals = set(featValues)
    for value in uniqueVals:
        subLabels = labels[:]
        myTree[bestFeatLabel][value] = createTree(splitDataSet(dataSet, bestFeat, value), subLabels)
      
    return myTree#返回决策树，字典形式


dataSet, labels = createDataSet()
tree = createTree(dataSet, labels)
print(tree)