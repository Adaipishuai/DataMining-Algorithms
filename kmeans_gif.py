from numpy import *  
import numpy as np
import matplotlib.pyplot as plt  
from matplotlib.animation import FuncAnimation  

# 从文件中加载数据集
def loadDataSet(fileName):    
    dataMat = []  # 初始化一个空列表来存储数据
    fr = open(fileName)  # 打开指定名称的文件
    for line in fr.readlines():  # 逐行读取文件内容
        curLine = line.strip().split('\t')  # 去除行末的空白符并按制表符 ('\t') 分割
        fltLine = list(map(float, curLine))  # 将每个值转换为浮动类型
        dataMat.append(fltLine)  # 将处理后的数据添加到 dataMat 列表中
    return np.array(dataMat)  # 将列表转换为 numpy 数组并返回

# 计算两个向量之间的欧几里得距离
def distEclud(vecA, vecB):
    return sqrt(sum(power(vecA - vecB, 2)))  # 通过计算各个维度的差值的平方和再开方来计算欧几里得距离

# 在数据范围内随机初始化中心点
def randCent(dataSet, k):
    n = shape(dataSet)[1]  # 获取数据集中特征（列）的数量
    centroids = np.zeros((k, n))  # 初始化一个零数组来存储 k 个中心点（k x n 数组）
    for j in range(n):  # 遍历每个特征（列）
        minJ = min(dataSet[:, j])  # 找到第 j 个特征的最小值
        rangeJ = float(max(dataSet[:, j]) - minJ)  # 计算该特征的范围（最大值 - 最小值）
        centroids[:, j] = minJ + rangeJ * np.random.rand(k)  # 在该范围内随机生成 k 个中心点
    return centroids  # 返回初始化的中心点

# K-means 聚类算法
def kMeans(dataSet, k, distMeas=distEclud, createCent=randCent):
    m = shape(dataSet)[0]  # 获取数据集中的数据点数（行数）
    clusterAssment = np.zeros((m, 2))  # 初始化一个数组来存储每个数据点的聚类分配和距离
    centroids = createCent(dataSet, k)  # 使用 createCent 函数随机生成 k 个初始中心点
    clusterChanged = True  # 标志变量，表示聚类是否发生了变化
    all_centroids = []  # 用来记录每一轮迭代后的所有中心点
    all_cluster_assment = []  # 用来记录每一轮迭代后的所有聚类分配

    while clusterChanged:  # 当聚类发生变化时继续迭代
        clusterChanged = False  # 重置标志，假设没有变化
        for i in range(m):  # 遍历每个数据点
            minDist = float('inf')  # 设置一个初始的较大值作为最小距离
            minIndex = -1  # 初始化最近中心点的索引
            for j in range(k):  # 遍历每个中心点
                distJI = distMeas(centroids[j, :], dataSet[i, :])  # 计算数据点到每个中心点的距离
                if distJI < minDist:  # 如果当前距离小于最小距离
                    minDist = distJI  # 更新最小距离
                    minIndex = j  # 更新最近中心点的索引
            if clusterAssment[i, 0] != minIndex:  # 如果当前数据点的聚类分配发生了变化
                clusterChanged = True  # 设置标志为 True，表示聚类发生了变化
            clusterAssment[i, :] = minIndex, minDist**2  # 将数据点分配给最近的中心点，并保存该距离的平方
        all_centroids.append(centroids.copy())  # 将当前的中心点保存到 all_centroids 列表中
        all_cluster_assment.append(clusterAssment.copy())  # 将当前的聚类分配保存到 all_cluster_assment 列表中
        for cent in range(k):  # 遍历每个中心点来更新其位置
            ptsInClust = dataSet[np.nonzero(clusterAssment[:, 0] == cent)[0]]  # 获取所有被分配给当前聚类的点
            centroids[cent, :] = np.mean(ptsInClust, axis=0)  # 更新当前中心点为该聚类点的均值

    return all_centroids, all_cluster_assment  # 返回所有中心点和聚类分配的历史记录

# 更新动画中的绘图
def update_plot(frame, dataSet, k, all_centroids, all_cluster_assment, scat, centroids_plot):
    centroids = all_centroids[frame]  # 获取当前帧的中心点
    clusterAssment = all_cluster_assment[frame]  # 获取当前帧的聚类分配
    for artist in scat:  # 删除当前的散点图元素
        artist.remove()
    scat.clear()  # 清空散点图列表
    for i in range(k):  # 遍历每个聚类
        ptsInClust = dataSet[np.nonzero(clusterAssment[:, 0] == i)[0]]  # 获取当前聚类中的所有点
        scatter = plt.scatter(ptsInClust[:, 0], ptsInClust[:, 1])  # 绘制该聚类中的点
        scat.append(scatter)  # 将当前散点图元素添加到列表中
    centroids_plot.set_offsets(centroids)  # 更新中心点的位置
    return scat + [centroids_plot]  # 返回新的散点图对象列表

# 加载数据集
dataSet = loadDataSet('数据挖掘/testSet.txt')
k = 4  # 设置聚类的数量为 4

# 执行 K-means 聚类算法
all_centroids, all_cluster_assment = kMeans(dataSet, k)

# 设置绘图的 figure 和 axes
fig, ax = plt.subplots(figsize=(8, 6))
scat = []  # 初始化一个空列表，用于存储每一帧的散点图对象
centroids_plot = ax.scatter([], [], c='black', marker='x', s=100)  # 初始化一个空的黑色 'x' 标记的中心点

# 创建动画，更新每一帧的图像
ani = FuncAnimation(fig, update_plot, frames=len(all_centroids), 
                    fargs=(dataSet, k, all_centroids, all_cluster_assment, scat, centroids_plot),
                    interval=1000, repeat=False)  # 每隔 1秒更新一次，动画播放一次后结束
ani.save('1.gif', writer='imagemagick', fps=1)
plt.show()  # 显示动画
