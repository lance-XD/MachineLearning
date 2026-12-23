import mnist_loader
import matplotlib.pyplot as plt
# import network
import network2
import network3

# Windows 下正常显示中文和负号
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# 加载数据: 训练数据，验证数据，测试数据
training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
# 建立一个3层的神经网络，第一层输入神经元为784个，第二层隐藏层为30个，第三层输出层为10个

# net = network.Network([784, 30, 10])
# 使用交叉熵的损失函数
# net = network2.Network([784, 30, 10], cost=network2.CrossEntropyCost)
# 使用交叉熵的损失函数，叠加L1正则化
net = network3.Network([784, 30, 10], cost=network2.CrossEntropyCost)

# 使用随机梯度下降算法进行训练，训练30轮，每批为10组数据，学习率为3.0，测试数据为test_data的10000张手写数字图片
# net.SGD(training_data=training_data, epochs=30, mini_batch_size=10, eta=3.0, test_data=test_data)

# # 使用随机梯度下降算法进行训练，训练30轮，每批为10组数据，学习率相应减小为0.5，测试数据为test_data的10000张手写数字图片, 叠加L2正则化
# net.SGD(training_data=training_data, epochs=30, mini_batch_size=10, eta=0.5, lmbda=5.0, evaluation_data=validation_data,
#         monitor_evaluation_accuracy=True, monitor_evaluation_cost=True, monitor_training_accuracy=True,
#         monitor_training_cost=True)

# 使用随机梯度下降算法进行训练，训练30轮，每批为10组数据，学习率相应减小为0.5，测试数据为test_data的10000张手写数字图片, 叠加L2正则化
eval_cost, eval_acc, train_cost, train_acc = net.SGD(training_data=training_data, epochs=30, mini_batch_size=128,
                                                     eta=0.5, lmbda=2.0, evaluation_data=validation_data,
                                                     monitor_evaluation_accuracy=True, monitor_evaluation_cost=True,
                                                     monitor_training_accuracy=True,
                                                     monitor_training_cost=True)

# 4. 数据处理
n_train = len(training_data)  # 50000
n_eval = len(validation_data)  # 10000

# accuracy 返回的是答对个数，除以样本数得到比例
train_acc_rate = [float(a) / n_train for a in train_acc]
eval_acc_rate = [float(a) / n_eval for a in eval_acc]

# 转成普通 float，避免 0 维 CuPy 数组导致 matplotlib 报错
train_cost = [float(c) for c in train_cost]
eval_cost = [float(c) for c in eval_cost]

epoch_range = range(1, len(train_cost) + 1)

# ========== 图 1：准确率 ==========
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(epoch_range, train_acc_rate, marker="o", label="Training Accuracy")
ax1.plot(epoch_range, eval_acc_rate, marker="s", label="Validation Accuracy")
ax1.set_title("Accuracy over Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.grid(True)
ax1.legend()
fig1.tight_layout()
fig1.savefig("accuracy_result.png", dpi=150)

# ========== 图 2：代价 ==========
fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.plot(epoch_range, train_cost, marker="o", label="Training Cost")
ax2.plot(epoch_range, eval_cost, marker="s", label="Validation Cost")
ax2.set_title("Cost over Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Cost")
ax2.grid(True)
ax2.legend()
fig2.tight_layout()
fig2.savefig("cost_result.png", dpi=150)

# 同时弹出两个窗口显示
plt.show()

# 5. 打印最终结果
print("\n训练完成！")
print(f"最终训练集准确率: {train_acc_rate[-1]:.4%}")
print(f"最终验证集准确率: {eval_acc_rate[-1]:.4%}")
print(f"最终训练集代价  : {train_cost[-1]:.4f}")
print(f"最终验证集代价  : {eval_cost[-1]:.4f}")
