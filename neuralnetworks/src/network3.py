"""network2.py
~~~~~~~~~~~~~~

An improved version of network.py, implementing the stochastic
gradient descent learning algorithm for a feedforward neural network.
Improvements include the addition of the cross-entropy cost function,
regularization, and better initialization of network weights.  Note
that I have focused on making the code simple, easily readable, and
easily modifiable.  It is not optimized, and omits many desirable
features.

补充：1. 实现L1正则化，并找出由于普通神经网络的参数
     2. 进行Cuda改造
"""

#### Libraries
# Standard library
import json
import random
import sys

# import numpy as np
# Third-party libraries，改用cuda支持的cupy
import cupy as cp


#### Define the quadratic and cross-entropy cost functions

class QuadraticCost(object):

    @staticmethod
    def fn(a, y):
        """Return the cost associated with an output ``a`` and desired output
        ``y``.

        """
        return 0.5 * cp.linalg.norm(a - y) ** 2

    @staticmethod
    def delta(z, a, y):
        """Return the error delta from the output layer."""
        return (a - y) * sigmoid_prime(z)


class CrossEntropyCost(object):

    @staticmethod
    def fn(a, y):
        """Return the cost associated with an output ``a`` and desired output
        ``y``.  Note that cp.nan_to_num is used to ensure numerical
        stability.  In particular, if both ``a`` and ``y`` have a 1.0
        in the same slot, then the expression (1-y)*cp.log(1-a)
        returns nan.  The cp.nan_to_num ensures that that is converted
        to the correct value (0.0).

        """
        return cp.sum(cp.nan_to_num(-y * cp.log(a) - (1 - y) * cp.log(1 - a)))

    @staticmethod
    def delta(z, a, y):
        """Return the error delta from the output layer.  Note that the
        parameter ``z`` is not used by the method.  It is included in
        the method's parameters in order to make the interface
        consistent with the delta method for other cost classes.

        """
        return (a - y)


#### Main Network class
class Network(object):

    def __init__(self, sizes, cost=CrossEntropyCost):
        """The list ``sizes`` contains the number of neurons in the respective
        layers of the network.  For example, if the list was [2, 3, 1]
        then it would be a three-layer network, with the first layer
        containing 2 neurons, the second layer 3 neurons, and the
        third layer 1 neuron.  The biases and weights for the network
        are initialized randomly, using
        ``self.default_weight_initializer`` (see docstring for that
        method).

        """
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.default_weight_initializer()
        self.cost = cost

    def default_weight_initializer(self):
        """Initialize each weight using a Gaussian distribution with mean 0
        and standard deviation 1 over the square root of the number of
        weights connecting to the same neuron.  Initialize the biases
        using a Gaussian distribution with mean 0 and standard
        deviation 1.

        Note that the first layer is assumed to be an icput layer, and
        by convention we won't set any biases for those neurons, since
        biases are only ever used in computing the outputs from later
        layers.

        """
        self.biases = [cp.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [cp.random.randn(y, x) / cp.sqrt(x)
                        for x, y in zip(self.sizes[:-1], self.sizes[1:])]

    def large_weight_initializer(self):
        """Initialize the weights using a Gaussian distribution with mean 0
        and standard deviation 1.  Initialize the biases using a
        Gaussian distribution with mean 0 and standard deviation 1.

        Note that the first layer is assumed to be an icput layer, and
        by convention we won't set any biases for those neurons, since
        biases are only ever used in computing the outputs from later
        layers.

        This weight and bias initializer uses the same approach as in
        Chapter 1, and is included for purposes of comparison.  It
        will usually be better to use the default weight initializer
        instead.

        """
        self.biases = [cp.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [cp.random.randn(y, x)
                        for x, y in zip(self.sizes[:-1], self.sizes[1:])]

    def feedforward(self, a):
        """Return the output of the network if ``a`` is icput."""
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(cp.dot(w, a) + b)
        return a

    def SGD(self, training_data, epochs, mini_batch_size, eta,
            lmbda=0.0,
            evaluation_data=None,
            monitor_evaluation_cost=False,
            monitor_evaluation_accuracy=False,
            monitor_training_cost=False,
            monitor_training_accuracy=False):
        """Train the neural network using mini-batch stochastic gradient
        descent.  The ``training_data`` is a list of tuples ``(x, y)``
        representing the training icputs and the desired outputs.  The
        other non-optional parameters are self-explanatory, as is the
        regularization parameter ``lmbda``.  The method also accepts
        ``evaluation_data``, usually either the validation or test
        data.  We can monitor the cost and accuracy on either the
        evaluation data or the training data, by setting the
        appropriate flags.  The method returns a tuple containing four
        lists: the (per-epoch) costs on the evaluation data, the
        accuracies on the evaluation data, the costs on the training
        data, and the accuracies on the training data.  All values are
        evaluated at the end of each training epoch.  So, for example,
        if we train for 30 epochs, then the first element of the tuple
        will be a 30-element list containing the cost on the
        evaluation data at the end of each epoch. Note that the lists
        are empty if the corresponding flag is not set.

        """
        # 加上预置的数据转换逻辑，不用原本的数据结构
        training_data = [(cp.asarray(x), cp.asarray(y)) for x, y in training_data]
        if evaluation_data:
            evaluation_data = [(cp.asarray(x), y) for x, y in evaluation_data]

        if evaluation_data: n_data = len(evaluation_data)
        n = len(training_data)
        evaluation_cost, evaluation_accuracy = [], []
        training_cost, training_accuracy = [], []
        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [
                training_data[k:k + mini_batch_size]
                for k in range(0, n, mini_batch_size)]
            for mini_batch in mini_batches:
                self.update_mini_batch(
                    mini_batch, eta, lmbda, len(training_data))
            print(f"Epoch {j} training complete")
            if monitor_training_cost:
                cost = self.total_cost(training_data, lmbda)
                training_cost.append(cost)
                print(f"Cost on training data: {cost}")
            if monitor_training_accuracy:
                accuracy = self.accuracy(training_data, convert=True)
                training_accuracy.append(accuracy)
                print(f"Accuracy on training data: {accuracy / n}")
            if monitor_evaluation_cost:
                cost = self.total_cost(evaluation_data, lmbda, convert=True)
                evaluation_cost.append(cost)
                print(f"Cost on evaluation data: {cost}")
            if monitor_evaluation_accuracy:
                accuracy = self.accuracy(evaluation_data)
                evaluation_accuracy.append(accuracy)
                print(f"Accuracy on evaluation data: {accuracy / n_data}")
        return evaluation_cost, evaluation_accuracy, \
            training_cost, training_accuracy

    def update_mini_batch(self, mini_batch, eta, lmbda, n):
        # 拼成批量矩阵：x 是 (784, 1)，拼完 X 是 (784, m)
        X = cp.hstack([x for x, y in mini_batch])  # (784, m)
        Y = cp.hstack([y for x, y in mini_batch])  # (10, m)
        m = len(mini_batch)

        activations = [X]
        zs = []
        activation = X
        for b, w in zip(self.biases, self.weights):
            z = cp.dot(w, activation) + b  # (30, m), (10, m)
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)

        # 注意：数量是 num_layers - 1，不是 num_layers
        nabla_b = [None] * len(self.weights)
        nabla_w = [None] * len(self.weights)

        # 输出层误差（当前默认 CrossEntropyCost）
        delta = activations[-1] - Y  # (10, m)

        nabla_b[-1] = cp.sum(delta, axis=1, keepdims=True) / m
        nabla_w[-1] = cp.dot(delta, activations[-2].T) / m

        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)
            delta = cp.dot(self.weights[-l + 1].T, delta) * sp
            nabla_b[-l] = cp.sum(delta, axis=1, keepdims=True) / m
            nabla_w[-l] = cp.dot(delta, activations[-l - 1].T) / m

        # 权重更新（L1 正则化）
        self.weights = [
            w - eta * nabla_w[i] - eta * (lmbda / n) * cp.sign(w)
            for i, w in enumerate(self.weights)
        ]
        # 偏置更新
        self.biases = [
            b - eta * nabla_b[i] for i, b in enumerate(self.biases)
        ]

    def backprop(self, x, y):
        """Return a tuple ``(nabla_b, nabla_w)`` representing the
        gradient for the cost function C_x.  ``nabla_b`` and
        ``nabla_w`` are layer-by-layer lists of numpy arrays, similar
        to ``self.biases`` and ``self.weights``."""
        nabla_b = [cp.zeros(b.shape) for b in self.biases]
        nabla_w = [cp.zeros(w.shape) for w in self.weights]
        # feedforward
        activation = x
        activations = [x]  # list to store all the activations, layer by layer
        zs = []  # list to store all the z vectors, layer by layer
        for b, w in zip(self.biases, self.weights):
            z = cp.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)
        # backward pass
        delta = (self.cost).delta(zs[-1], activations[-1], y)
        nabla_b[-1] = delta
        nabla_w[-1] = cp.dot(delta, activations[-2].transpose())
        # Note that the variable l in the loop below is used a little
        # differently to the notation in Chapter 2 of the book.  Here,
        # l = 1 means the last layer of neurons, l = 2 is the
        # second-last layer, and so on.  It's a renumbering of the
        # scheme in the book, used here to take advantage of the fact
        # that Python can use negative indices in lists.
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)
            delta = cp.dot(self.weights[-l + 1].transpose(), delta) * sp
            nabla_b[-l] = delta
            nabla_w[-l] = cp.dot(delta, activations[-l - 1].transpose())
        return (nabla_b, nabla_w)

    def accuracy(self, data, convert=False, batch_size=1000):
        correct = 0
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]

            X = cp.hstack([x for x, y in batch])  # (784, B)
            A = X
            for b, w in zip(self.biases, self.weights):
                A = sigmoid(cp.dot(w, A) + b)

            pred = cp.argmax(A, axis=0)  # (B,)

            if convert:
                Y = cp.hstack([y for x, y in batch])  # (10, B)
                true = cp.argmax(Y, axis=0)
            else:
                true = cp.asarray([y for x, y in batch])

            correct += int(cp.sum(pred == true).item())  # 每批只同步一次

        return correct

    def total_cost(self, data, lmbda, convert=False, batch_size=1000):
        cost = 0.0
        n = len(data)

        for i in range(0, n, batch_size):
            batch = data[i:i + batch_size]

            X = cp.hstack([x for x, y in batch])  # (784, B)
            A = X
            for b, w in zip(self.biases, self.weights):
                A = sigmoid(cp.dot(w, A) + b)

            if convert:
                Y = cp.hstack([vectorized_result(y) for x, y in batch])
            else:
                Y = cp.hstack([y for x, y in batch])

            # self.cost.fn 对 (10, B) 矩阵逐元素计算，结果是一个标量
            cost += float(self.cost.fn(A, Y).item()) / n

        # L1 正则化项
        reg = sum(cp.sum(cp.abs(w)) for w in self.weights)
        cost += float((lmbda / n) * reg.item())

        return cost

    def save(self, filename):
        """Save the neural network to the file ``filename``."""
        data = {"sizes": self.sizes,
                "weights": [w.tolist() for w in self.weights],
                "biases": [b.tolist() for b in self.biases],
                "cost": str(self.cost.__name__)}
        f = open(filename, "w")
        json.dump(data, f)
        f.close()


#### Loading a Network
def load(filename):
    """Load a neural network from the file ``filename``.  Returns an
    instance of Network.

    """
    f = open(filename, "r")
    data = json.load(f)
    f.close()
    cost = getattr(sys.modules[__name__], data["cost"])
    net = Network(data["sizes"], cost=cost)
    net.weights = [cp.array(w) for w in data["weights"]]
    net.biases = [cp.array(b) for b in data["biases"]]
    return net


#### Miscellaneous functions
def vectorized_result(j):
    """Return a 10-dimensional unit vector with a 1.0 in the j'th position
    and zeroes elsewhere.  This is used to convert a digit (0...9)
    into a corresponding desired output from the neural network.

    """
    e = cp.zeros((10, 1))
    e[j] = 1.0
    return e


def sigmoid(z):
    """The sigmoid function."""
    return 1.0 / (1.0 + cp.exp(-z))


def sigmoid_prime(z):
    """Derivative of the sigmoid function."""
    return sigmoid(z) * (1 - sigmoid(z))


if __name__ == "__main__":
    # # 1. 测试初始化效果
    # sizes = [10, 200, 100]
    # bias = [cp.random.randn(y, 1) for y in sizes[1:]]
    # weights = [cp.random.randn(y, x)/ cp.sqrt(x)
    #            for x, y in zip(sizes[:-1], sizes[1:])]
    #
    # print("bias:", bias)
    # print("weights:", weights)
    #
    # for bia in bias:
    #     print(f"偏置均值: {cp.mean(bia):.4f}, 标准差: {cp.std(bia):.4f} (理论标准差: 1.0)")
    #
    # for idx, w in enumerate(weights):
    #     print(f"权重均值: {cp.mean(w):.4f}, 标准差: {cp.std(w):.4f} (理论标准差: {1.0 / sizes[idx] ** 0.5})")

    # # 2.测试nan_to_num
    # print(f"{0 * cp.inf}的替换结果为：{cp.nan_to_num(0 * cp.inf)}")
    # print(f"{cp.inf}的替换结果为：{cp.nan_to_num(cp.inf)}")
    #
    # print(f"函数cp.log的底数验证式: loge={cp.log(cp.e)}")

    # # 3. 测试argmax
    # cp_arr = [cp.random.randn(1, x) for x in [10, 20, 20]]
    # print(f"arr: {cp_arr}")
    # for arr in cp_arr:
    #     print(f"max index: {cp.argmax(arr)}")

    # # 4.测试类名属性
    # class CrossEntropyCost:
    #     @staticmethod
    #     def info():
    #         return "我是交叉熵代价类"
    #
    #
    # class QuadraticCost:
    #     @staticmethod
    #     def info():
    #         return "我是二次代价类"
    #
    #
    # # 模拟从 JSON 读出来的字符串
    # data = {"cost": "CrossEntropyCost"}
    #
    # # 1. 查看当前模块名和对象
    # print("当前 __name__:", __name__)
    # current_module = sys.modules[__name__]
    # print("sys.modules[__name__] 是模块对象:", current_module)
    #
    # # 2. 动态获取类
    # cost_cls = getattr(current_module, data["cost"])
    # print("getattr 得到的对象:", cost_cls)  # <class '__main__.CrossEntropyCost'>
    # print("调用类方法验证:", cost_cls.info())
    #
    # # 3. 换成 QuadraticCost 也能自动获取
    # data2 = {"cost": "QuadraticCost"}
    # cost_cls2 = getattr(sys.modules[__name__], data2["cost"])
    # print("换一个字符串得到:", cost_cls2)
    # print("调用类方法验证:", cost_cls2.info())
    pass