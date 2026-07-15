from numpy import *
import pprint
#加载数据集
def loadDataSet(fileName):
    dataMat = []#创建空列表，用于存储数据集
    fr = open(fileName)#打开文件
    for line in fr.readlines():#逐行读取数据
        curLine = line.split()#按tab分割数据
        dataMat.append(curLine)#添加到数据集列表
    return list(map(set, dataMat))#返回数据集（列表）

#创建候选项集C1
def createC1(dataSet):
    C1 = []#创建空列表，用于存储候选项集C1
    for transaction in dataSet:#遍历读取的数据集中的每一项
        for item in transaction:#遍历每一项中的每一项（数据集每一行有23个数据项）
            if not [item] in C1:#如果该项不在候选项集C1中，则添加到候选项集C1中
                C1.append([item])
    C1.sort()#候选项集C1排序
    return list(map(frozenset, C1))#返回候选项集C1

#计算每个候选项集的支持度
def scanD(D, Ck, minSupport):
    ssCnt = {}#创建空字典，用于存储每个候选项集的支持度
    numItems = 1.0#计数，用于计算候选项集的支持度
    for tid in D:#遍历数据集中的每一项（D此时是集合）
        for can in Ck:#遍历候选项集Ck中的每一项（Ck此时是frozenset）
            if can.issubset(tid):#如果can是tid的子集，则说明can是tid的超集，则将can的支持度加1
                if not can in ssCnt: ssCnt[can]=1#如果can不在ssCnt中，则添加can并赋值为1
                else: ssCnt[can] += 1#如果can在ssCnt中，则将can的支持度加1
        numItems += 1
    retList = []#创建空列表，用于存储满足最小支持度的候选项集
    supportData = {}#创建空字典，用于存储每个候选项集的支持度
    for key in ssCnt:#遍历ssCnt中的每一项
        support = ssCnt[key]/numItems#计算候选项集的支持度
        if support >= minSupport:#如果候选项集的支持度大于等于最小支持度，则添加到满足最小支持度的候选项集列表中
            retList.insert(0,key)
        supportData[key] = support#将候选项集的支持度添加到supportData字典中
    return retList, supportData#返回满足最小支持度的候选项集列表和支持度字典

#生成更高阶候选项集
def aprioriGen(Lk, k): #creates Ck
    retList = []#创建空列表，用于存储生成的候选项集
    lenLk = len(Lk)#计算Lk的长度
    for i in range(lenLk):#遍历Lk中的每一项
        for j in range(i+1, lenLk):
            L1 = list(Lk[i])[:k-2]; L2 = list(Lk[j])[:k-2]#取出Lk的前k-2项
            L1.sort(); L2.sort()#排序
            if L1==L2:#如果L1和L2的前k-2项相同，则说明这两个项是同一个集合的超集，则将这两个集合合并为一个集合
                retList.append(Lk[i] | Lk[j])
    return retList#返回生成的候选项集

#实现Apriori算法
def apriori(dataSet,minSupport):
    C1 = createC1(dataSet)#生成候选项集C1
    D = dataSet#数据集
    L1, supportData = scanD(D, C1, minSupport)#扫描数据集D，计算候选项集C1的支持度
    L = [L1]#创建列表L，用于存储满足最小支持度的候选项集列表
    k = 2
    while (len(L[k-2]) > 0):#当候选项集列表L的长度大于0时，继续执行循环
        Ck = aprioriGen(L[k-2], k)
        Lk, supK = scanD(D, Ck, minSupport)
        supportData.update(supK)
        L.append(Lk)
        k += 1
    return L, supportData#返回满足最小支持度的候选项集列表和支持度字典
pprint.pprint(apriori(loadDataSet('mushroom.dat'),0.9))