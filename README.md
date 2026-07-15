# 数据挖掘算法实现

本项目使用 Python 从零实现了 4 类经典数据挖掘算法，涵盖分类、聚类、关联规则三大任务，并对算法原理、关键公式与可视化结果进行了完整呈现。

## 算法清单

| 算法 | 任务类型 | 文件 | 核心实现 |
|------|----------|------|----------|
| 感知器 (Perceptron) | 二分类 | `ANN.py` | 权重更新规则、激活函数、OR 函数训练 |
| 决策树 (ID3) | 分类 | `dtree.py` / `dtree.ipynb` | 香农熵、信息增益、递归建树 |
| 决策树可视化 | 可视化 | `plottree.py` / `plottree.ipynb` | matplotlib 绘制树结构、节点/叶子统计 |
| K-Means 聚类 | 聚类 | `kmeans.ipynb` / `kmeans_gif.py` | 欧氏距离、质心更新、肘部法则选 K、离群点去除、GIF 动画 |
| Apriori | 关联规则 | `apriori.py` | 频繁项集生成、支持度计算、候选项集剪枝 |

## 项目结构

```
数据挖掘/
├── ANN.py              # 感知器实现（OR 函数）
├── dtree.py            # ID3 决策树实现
├── dtree.ipynb         # 决策树 Notebook（含运行结果）
├── plottree.py         # 决策树可视化
├── plottree.ipynb      # 可视化 Notebook
├── kmeans.ipynb        # K-Means 聚类（含肘部法则、离群点处理）
├── kmeans_gif.py       # K-Means 迭代过程 GIF 动画
├── apriori.py          # Apriori 关联规则算法
└── testSet.txt         # K-Means 使用的数据集（80 个二维样本）
```

## 运行环境

- Python 3.x
- 依赖库：numpy、matplotlib、scipy

## 运行方式

```bash
# 感知器
python ANN.py

# 决策树
python dtree.py

# 决策树可视化
python plottree.py

# K-Means GIF 动画（需要 ImageMagick）
python kmeans_gif.py

# Apriori（需要 mushroom.dat 数据集）
python apriori.py
```

Notebook 文件（`.ipynb`）可使用 Jupyter Notebook / JupyterLab 打开运行。

## 关键技术点

- **感知器**：手写前向传播与权重更新，理解线性分类器训练过程
- **决策树**：基于香农熵计算信息增益，递归选择最优划分特征
- **K-Means**：实现完整迭代流程，并通过肘部法则（SSE）自动选取最优 K 值，结合 Z-score 去除离群点
- **Apriori**：实现候选项集生成与支持度剪枝，理解频繁项集逐层迭代思想
