#以最简单的线性回归模型来演示深度学习的基本流程



import torch
import matplotlib.pyplot as plt
import os

# 选择设备，有GPU则用GPU，否则用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")



#torch.manual_seed(42)  # 固定随机种子，保证每次运行结果可复现



# 1. 创建形状为 [50, 1] 的二维张量 X：50 个样本，每个样本 1 个特征
# 直接按 nn.Linear 要求的 [样本数, 特征数] 布局造数据，后面无需再转置
X = torch.arange(0, 10, 0.2, dtype=torch.float32).reshape(50, 1)  # 指定 float32，与 Linear 层权重类型一致

# 2. 创建 Y = 0.7 * X + 3（广播机制：标量 3 自动扩展为 [50, 1]）
Y = 0.7 * X + 3

# 3. 按 8:2 划分训练集和测试集（沿第 0 维切分：前 40 个样本训练，后 10 个样本测试）
X_train, X_test = torch.split(X, [40, 10], dim=0)  # X_train [40, 1]，X_test [10, 1]
Y_train, Y_test = torch.split(Y, [40, 10], dim=0)

# 将数据移到指定设备（全批量训练，只需一次性迁移）
X_train, X_test = X_train.to(device), X_test.to(device)
Y_train, Y_test = Y_train.to(device), Y_test.to(device)

# 创建线性回归模型：nn.Linear 创建时权重和偏置本身就是随机初始化的

model = torch.nn.Linear(1, 1).to(device)  # 创建后移到指定设备


# 创建MAE损失函数（平均绝对误差）
criterion = torch.nn.L1Loss().to(device)  # 无参数时是空操作，统一放在设备上保持习惯
# 创建SGD优化器，学习率可根据效果调整
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)



# 训练 + 测试循环
epochs = 1000
train_losses = []
test_losses = []

for epoch in range(epochs):
    # 1) 训练循环
    model.train()                      # 将模型设置为训练模式（这是模型的默认状态）
    Y_pred_train = model(X_train)      # 前向传播 [40, 1]
    train_loss = criterion(Y_pred_train, Y_train)
    optimizer.zero_grad()              # 清空上一步梯度
    train_loss.backward()              # 反向传播
    optimizer.step()                   # 更新参数
    train_losses.append(train_loss.detach())  # 暂存张量，避免每epoch的.item()触发GPU→CPU同步

    # 2) 测试循环
    model.eval()                       # 将模型设置为评估模式
    with torch.inference_mode():
        Y_pred_test = model(X_test)    # [10, 1]
        test_loss = criterion(Y_pred_test, Y_test)
    test_losses.append(test_loss.detach())  # 同上，绘图前统一转回CPU

    

# 3) 作图：训练损失（橙色）+ 测试损失（蓝色）
# 绘图前将1000个损失张量一次性转回CPU（全程仅这一次同步，曲线数值不变）
train_losses = torch.stack(train_losses).cpu().numpy()
test_losses = torch.stack(test_losses).cpu().numpy()
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), train_losses, c='orange', label='Train Loss')
plt.plot(range(1, epochs + 1), test_losses, c='blue', label='Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MAE)')
plt.title('Training and Test Loss per Epoch')
plt.legend()
plt.grid(True)
plt.show()






# 使用训练好的模型对测试数据进行预测
model.eval()
with torch.inference_mode():
    Y_pred = model(X_test)  # 对测试集进行预测

# 散点图：训练数据（蓝色）+ 测试数据真实值（绿色）+ 测试数据预测值（红色）
plt.figure(figsize=(8, 6))
plt.scatter(X_train.cpu().numpy(), Y_train.cpu().numpy(), c='blue', s=15, label='Training data')  # matplotlib只接受CPU张量
plt.scatter(X_test.cpu().numpy(), Y_test.cpu().numpy(), c='green', s=15, label='Testing data')
plt.scatter(X_test.cpu().numpy(), Y_pred.cpu().numpy(), c='red', s=15, label='Predictions')
plt.legend()
plt.show()

# 打印模型学到的参数（权重和偏置）
print(f"模型权重 (Weight): {model.weight.item():.4f}  (真实值: 0.7)")
print(f"模型偏置 (Bias):   {model.bias.item():.4f}  (真实值: 3.0)")





# 用state_dict()保存模型到models文件夹下，命名为LinearRegression_model
model_save_path = os.path.join("models", "LinearRegression_model.pth")
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)  # 确保models目录存在
torch.save(model.state_dict(), model_save_path)
print(f"模型已保存到 {model_save_path}")


# 加载保存的模型权重
# 1) 先创建一个新的模型实例（结构必须与保存时的模型完全一致，即输入维度 1、输出维度 1）
loaded_model = torch.nn.Linear(1, 1).to(device)  # 新模型同样放到设备上

# 2) 加载之前保存的 state_dict（权重和偏置），map_location确保权重能加载到当前设备
loaded_model.load_state_dict(torch.load(model_save_path, map_location=device))

# 3) 将模型设置为评估模式（进行推理前务必调用）
loaded_model.eval()

# 4) 使用加载的模型进行推理
with torch.inference_mode():
    # 构造一个新的输入数据点，例如 x = 5.0
    new_input = torch.tensor([[5.0]], dtype=torch.float32, device=device)  # 形状必须是 [样本数, 特征数]，直接在设备上创建
    loaded_pred = loaded_model(new_input)

print(f"加载的模型预测值 (x=5.0): {loaded_pred.item():.4f}  (真实值: {0.7 * 5.0 + 3:.4f})")

# 5) 验证：加载的模型参数应与原模型一致
print(f"加载的模型权重 (Weight): {loaded_model.weight.item():.4f}")
print(f"加载的模型偏置 (Bias):   {loaded_model.bias.item():.4f}")
