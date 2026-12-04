import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
import os

# 设置数据创建的超参数
NUM_CLASSES = 4  # 类别数量
NUM_FEATURES = 2  # 特征数量
NUM_HIDDEN = 8  # 隐藏层神经元数量
RANDOM_SEED = 42  # 随机种子，确保结果可复现

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

torch.manual_seed(RANDOM_SEED)

# 1. 创建多类别数据
X_blob, y_blob = make_blobs(
    n_samples=1000,  # 生成 1000 个样本
    n_features=NUM_FEATURES,  # 输入特征数量
    centers=NUM_CLASSES,  # 类别数量
    cluster_std=1.5,  # 为数据集添加一些抖动（可以尝试更改为 1.0，看看变化）
    random_state=RANDOM_SEED  # 设置随机种子，确保每次生成的数据相同
)

# 2. 将数据转换为 PyTorch 张量
X_blob = torch.from_numpy(X_blob).type(torch.float)  # 将输入特征转换为 float 类型的张量
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)  # 将标签转换为 Long 类型的张量
print(X_blob[:5], y_blob[:5])  # 输出前 5 个数据点，查看转换后的结果

# 3. 将数据分割为训练集和测试集
X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(
    X_blob,  # 输入数据
    y_blob,  # 标签数据
    test_size=0.2,  # 20% 的数据用于测试
    random_state=RANDOM_SEED  # 设置随机种子，确保每次拆分结果相同
)

# 4. 将数据移动到设备
X_blob_train, X_blob_test = X_blob_train.to(device), X_blob_test.to(device)
y_blob_train, y_blob_test = y_blob_train.to(device), y_blob_test.to(device)

# 5. 绘制数据
plt.figure(figsize=(10, 7))  # 设置图形大小
plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu)  # 绘制散点图，并根据标签着色
plt.show()


# 6. 构建模型：三个线性层，层与层之间放 ReLU 激活函数
model = nn.Sequential(
    nn.Linear(in_features=NUM_FEATURES, out_features=NUM_HIDDEN),
    nn.ReLU(),
    nn.Linear(in_features=NUM_HIDDEN, out_features=NUM_HIDDEN),
    nn.ReLU(),
    nn.Linear(in_features=NUM_HIDDEN, out_features=NUM_CLASSES),
).to(device)

print(model)

# 7. 创建损失函数和优化器：交叉熵 + SGD
loss_fn = nn.CrossEntropyLoss().to(device)  # 无参数时是空操作，但若传入weight等带张量的参数则必须在设备上
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 8. 计算准确率
def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum()  # 保持为张量，避免.item()触发GPU→CPU同步
    return (correct / len(y_pred)) * 100  # 返回0维张量，f-string格式化输出时行为不变


# 9. 训练循环和测试循环
epochs = 100

for epoch in range(epochs):
    ### 训练
    model.train()
    y_logits = model(X_blob_train)  # 输出原始 logits
    y_pred = y_logits.argmax(dim=1)  # 直接取最大logit的索引（softmax是单调变换，argmax结果不变）
    loss = loss_fn(y_logits, y_blob_train)
    acc = accuracy_fn(y_true=y_blob_train, y_pred=y_pred)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    ### 测试
    model.eval()
    with torch.inference_mode():
        test_logits = model(X_blob_test)
        test_pred = test_logits.argmax(dim=1)  # 直接取最大logit的索引，省去softmax计算
        test_loss = loss_fn(test_logits, y_blob_test)
        test_acc = accuracy_fn(y_true=y_blob_test, y_pred=test_pred)

    # 每隔 10 轮输出一次结果
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test Loss: {test_loss:.5f}, Test Acc: {test_acc:.2f}%")

model.eval()
with torch.inference_mode():
    y_logits = model(X_blob_test)
    y_pred_probs = torch.softmax(y_logits, dim=1) 
    y_pred = y_pred_probs.argmax(dim=1)

print(y_logits[:10])
print(y_pred_probs[:10])
print(y_pred[:10])


# 用state_dict()保存模型到models文件夹下
model_save_path = os.path.join("models", "MLP_model.pth")
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)  # 确保models目录存在
torch.save(model.state_dict(), model_save_path)
print(f"模型已保存到 {model_save_path}")


# 加载保存的模型权重
# 1) 先创建一个新的模型实例（结构必须与保存时完全一致）
loaded_model = nn.Sequential(
    nn.Linear(in_features=NUM_FEATURES, out_features=NUM_HIDDEN),
    nn.ReLU(),
    nn.Linear(in_features=NUM_HIDDEN, out_features=NUM_HIDDEN),
    nn.ReLU(),
    nn.Linear(in_features=NUM_HIDDEN, out_features=NUM_CLASSES),
).to(device)

# 2) 加载之前保存的 state_dict，map_location确保权重能加载到当前设备
loaded_model.load_state_dict(torch.load(model_save_path, map_location=device))

# 3) 将模型设置为评估模式（进行推理前务必调用）
loaded_model.eval()

# 4) 使用加载的模型进行推理，并验证与原模型预测结果一致
with torch.inference_mode():
    loaded_pred = loaded_model(X_blob_test).argmax(dim=1)  # 直接取最大logit的索引，省去softmax

print(f"加载模型的预测标签: {loaded_pred[:10]}")
print(f"与原模型预测完全一致: {torch.equal(loaded_pred, y_pred)}")
