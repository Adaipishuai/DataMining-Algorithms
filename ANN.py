# 定义感知器类
class Perceptron(object):
    def __init__(self, num, activator):
        """
        初始化感知器
        :param num: 输入向量的维度
        :param activator: 激活函数，用于将感知器的线性输出映射为非线性输出
        """
        self.activator = activator  # 激活函数
        self.weights = [0.0 for _ in range(num)]  # 初始化权重为0
        self.bias = 0  # 初始化偏置为0

    def __str__(self):
        """
        返回感知器的权重和偏置
        """
        return 'weight: %s\n  bias: %f\n' % (self.weights, self.bias)

    def predict(self, input_vec):
        """
        根据输入向量，计算感知器的输出
        :param input_vec: 输入向量
        :return: 输出结果
        """
        # 计算加权和并通过激活函数
        return self.activator(
            sum(
                list(
                    map(
                        lambda x, y: x * y,  # x是权重，y是输入
                        self.weights, input_vec
                    )
                )
            ) + self.bias  # 加上偏置
        )

    def train(self, input_vecs, labels, iterations, rate):
        """
        训练感知器
        :param input_vecs: 训练数据输入
        :param labels: 训练数据输出
        :param iterations: 迭代次数
        :param rate: 学习率
        """
        for _ in range(iterations):
            self._one_iteration(input_vecs, labels, rate)

    def _one_iteration(self, input_vecs, labels, rate):
        """
        一次完整的训练迭代
        :param input_vecs: 训练数据输入
        :param labels: 训练数据输出
        :param rate: 学习率
        """
        samples = zip(input_vecs, labels)
        for input_vec, label in samples:
            output = self.predict(input_vec)  # 计算当前感知器的输出
            self._update_weights(input_vec, output, label, rate)

    def _update_weights(self, input_vec, output, label, rate):
        """
        更新感知器的权重和偏置
        :param input_vec: 单个训练样本输入
        :param output: 感知器的预测输出
        :param label: 真实标签
        :param rate: 学习率
        """
        delta = label - output  # 计算误差
        # 更新权重
        self.weights = list(
            map(
                lambda x, y: x + y * rate * delta,
                self.weights, input_vec
            )
        )
        # 更新偏置
        self.bias += rate * delta

# 定义激活函数
def activate(x):
    """
    激活函数，将输入映射到0或1,正1，负0
    """
    if x > 0:
        return 1
    return 0

# 定义 OR 函数的训练数据
def get_train_dataset():
    """
    获取训练数据
    :return: 输入向量和对应标签
    """
    input_vecs = [[0, 0], [0, 1], [1, 0], [1, 1]]  # 输入
    labels = [0, 1, 1, 1]  # OR 函数的标签
    return input_vecs, labels

# 训练感知器
def train_data():
    """
    训练感知器用于实现 OR 函数
    :return: 训练好的感知器
    """
    perceptron = Perceptron(2, activate)  # 创建感知器，输入维度为2
    input_vecs, labels = get_train_dataset()
    perceptron.train(input_vecs, labels, 20, 0.1)  # 训练20次，学习率为0.1
    return perceptron

# 测试感知器
result = train_data()
print(result)
print('1 OR 1 = %d' % result.predict([1, 1]))
print('0 OR 0 = %d' % result.predict([0, 0]))
print('1 OR 0 = %d' % result.predict([1, 0]))
print('0 OR 1 = %d' % result.predict([0, 1]))
