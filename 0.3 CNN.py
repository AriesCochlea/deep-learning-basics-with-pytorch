'''
在AI大模型时代，CNN仍然具有学习价值，原因如下：

CNN 仍然是首选的场景：
- 资源受限的端侧部署（手机、嵌入式、边缘设备）——MobileNet/EfficientNet 系列参数小、延迟低、硬件优化极其成熟
- 小数据集从头训练——归纳偏置相当于“免费先验”，几十万张以内 CNN 往往打过 ViT
- 对延迟敏感的实时任务：目标检测（YOLO 系）、工业质检、医学影像中局部特征主导的任务

ViT 更合适的场景：
- 有大规模数据或能利用预训练权重——ViT 的弱归纳偏置在大数据下反而成了“上限更高”
- 全局依赖建模：长距离上下文、图像-文本多模态任务（CLIP 就是 ViT + 文本编码器）
- 统一架构需求：一个 transformer 骨架同时处理图、文、视频，工程上更省心

选型时：
“从头训练且数据少 → CNN；
可预训练/多模态/大规模 → ViT”这个粗规则覆盖了 90% 的决策

'''






"""
MNIST 就是"NIST 数据集的修改版”，后来成为手写数字识别的基准数据集。
FashionMNIST 定位是 MNIST 手写数字数据集的“直接替代品”——接口、图像尺寸、数据划分完全一致，只是内容从数字换成了 10 类服饰商品。
它的难度比 MNIST 高：像“套头衫 vs 外套”“T恤 vs 衬衫”这类类别外观接近，是模型最容易混淆的地方，因此常用来验证 CNN 流程和做入门基准测试。

基本属性：
    - 图像：28×28 单通道灰度图，像素值 0–255
    - 规模：训练集 60,000 张，测试集 10,000 张
    - 类别：10 类，标签 0–9
        0 T-shirt/top（T恤/上衣）   1 Trouser（裤子）
        2 Pullover（套头衫）        3 Dress（连衣裙）
        4 Coat（外套）              5 Sandal（凉鞋）
        6 Shirt（衬衫）             7 Sneaker（运动鞋）
        8 Bag（包）                 9 Ankle boot（短靴）
    - 易混淆类别：套头衫/外套、T恤/衬衫等外观接近

PyTorch 加载示例：
    import torchvision.datasets as datasets
    from torchvision import transforms

    data = datasets.FashionMNIST(
        root='./dataset',                       # 数据下载保存路径
        train=True,                          # True 取训练集，False 取测试集
        download=True,                       # 本地不存在时自动下载
        transform=transforms.ToTensor(),     # 将图片从PIL格式转换为Torch张量，0.0–1.0 的浮点数
        target_transform=None                # 是否对标签进行转换
    )

    # 每个样本为 (image, label) 元组：
    # image 形状 [1, 28, 28]即[颜色通道数, 高度, 宽度]，label 为 0–9 的整数类别索引
    # 颜色通道为1意味着是灰度图。如果颜色通道数为3，就是RGB图：形状为 [3, 28, 28]，对应RGB三通道
    # pytorch通常接受NCWH作为默认格式，N代表图像数量，C代表颜色通道数，H代表高度，W代表宽度
"""


# 导入PyTorch
import torch
from torch import nn

# 导入torchvision中的数据集和变换工具
from torchvision import datasets
from torchvision.transforms import ToTensor

# 导入matplotlib用于可视化
import matplotlib.pyplot as plt

# 导入DataLoader用于批量加载数据
from torch.utils.data import DataLoader

# 导入tqdm库，用于显示进度条
from tqdm.auto import tqdm

# 导入混淆矩阵计算和可视化工具
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix

import random
import os


# 超参数
EPOCHS = 5  # 训练轮次
BATCH_SIZE = 32  # 批次大小
NUM_WORKERS = 4  # DataLoader加载数据的子进程数（Windows下必须配合 if __name__ == "__main__" 使用）


"""
模型架构参考自TinyVGG，来源: 
https://poloclub.github.io/cnn-explainer/
"""

# 创建一个卷积神经网络（CNN）模型
class FashionMNISTModel(nn.Module):
    def __init__(self, input_channels: int, hidden_units: int, output_features: int):
        super().__init__()
        # 第一层卷积块
        self.block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_channels, 
                      out_channels=hidden_units, 
                      kernel_size=3,  # 卷积核大小
                      stride=1,  # 步长为1
                      padding=1),  # 填充为1，保持输入输出的尺寸一致
            nn.ReLU(),  # ReLU激活函数
            nn.Conv2d(in_channels=hidden_units, 
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 最大池化层，步长和卷积核大小相同
        )
        # 第二层卷积块
        self.block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 最大池化层，stride 默认值就是和kernel_size相同
        )
        # 分类层（全连接层）
        self.classifier = nn.Sequential(
            nn.Flatten(),  # 展平操作，将多维的特征图转换为一维向量
            # 输入是 28×28，两次 MaxPool2d(2) 各让宽高减半：28×28 -> 14×14 -> 7×7
            nn.Linear(in_features=hidden_units*7*7, 
                      out_features=output_features)  # 输出为类别数
        )
    
    def forward(self, x: torch.Tensor):
        # 前向传播过程
        x = self.block_1(x)  # 通过第一个卷积块
        x = self.block_2(x)  # 通过第二个卷积块
        x = self.classifier(x)  # 通过分类层
        return x


# 定义准确率计算函数
def accuracy_fn(y_true, y_pred):
    """
    计算真实标签和预测标签之间的准确率。
    
    参数:
        y_true (torch.Tensor): 真实标签
        y_pred (torch.Tensor): 预测标签
    
    返回:
        torch.Tensor: 准确率百分比（0维张量）。刻意不调用.item()，
        避免在每个批次触发GPU→CPU同步，累加完成后统一取值即可
    """
    correct = torch.eq(y_true, y_pred).sum()  # 计算正确预测的数量（保持为张量）
    acc = (correct / len(y_pred)) * 100  # 计算准确率百分比
    return acc


def main():
    torch.manual_seed(42)  # 设置随机种子，确保每次结果一致

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 选择设备，有GPU则用GPU，否则用CPU
    print(f"Using device: {device}")

    # 输入尺寸固定时，让cuDNN自动基准测试并选择最快的卷积算法（仅GPU有效，不改变计算结果）
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # pin_memory只对GPU训练有意义：锁页内存可加速CPU→GPU传输
    pin_memory = device.type == "cuda"

    train_data = datasets.FashionMNIST(
        root="./dataset", # 数据下载保存路径
        train=True, # 获取训练数据
        download=True, # 如果数据不存在则下载
        transform=ToTensor(), # 将图片从PIL格式转换为Torch张量
        target_transform=None
    )

    # 设置测试数据
    test_data = datasets.FashionMNIST(
        root="dataset", 
        train=False, # 获取测试数据
        download=True, 
        transform=ToTensor() # 将图片从PIL格式转换为Torch张量
    )

    # 获取类别名称列表，如 ["T-shirt/top", "Trouser", ...]
    class_names = train_data.classes

    # 查看第一个样本
    image, label = train_data[0]
    plt.imshow(image[0], cmap="gray")
    plt.title(f"Label: {label}")  # 显示标签
    plt.axis('off')  # 关闭坐标轴
    plt.show()

    # 将数据集转换为可迭代的小批次
    # num_workers用子进程并行加载数据，persistent_workers让子进程在epoch间保持存活，避免每轮重建
    train_dataloader = DataLoader(train_data,
        batch_size=BATCH_SIZE, # 每个批次包含多少样本？
        shuffle=True, # 每个训练周期是否打乱数据？
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=True
    )

    test_dataloader = DataLoader(test_data,
        batch_size=BATCH_SIZE,
        shuffle=False, # 测试数据通常不需要打乱
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=True
    )

    print(f"训练集Dataloader的长度: {len(train_dataloader)} 批次，每批次 {BATCH_SIZE} 个样本")
    print(f"测试集Dataloader的长度: {len(test_dataloader)} 批次，每批次 {BATCH_SIZE} 个样本")

    # 创建模型并移到指定设备（GPU/CPU）
    model = FashionMNISTModel(input_channels=1,  # 输入通道数为1（灰度图像）
        hidden_units=10,  # 隐藏层单元数
        output_features=len(class_names)  # 输出类别数（FashionMNIST有10类）
    ).to(device)

    # 设置损失函数和优化器
    loss_fn = nn.CrossEntropyLoss().to(device)  # 交叉熵损失函数，内部已经 打包了 Softmax + 取对数 + 负对数似然 三步；移到device上与模型、数据保持一致（对带权重缓冲区的损失函数是必需的）
    optimizer = torch.optim.SGD(params=model.parameters(), lr=0.1)  # 随机梯度下降优化器

    # 遍历每个训练周期，并显示进度条
    for epoch in tqdm(range(EPOCHS), desc="Training epochs"):
        print(f"\nEpoch: {epoch} ")
        
        # 训练步骤
        model.train()  # 将模型设为训练模式
        train_loss = 0
        train_acc = 0
        # 遍历训练数据加载器中的每个批次
        for batch, (X, y) in enumerate(train_dataloader):
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)  # 将数据异步移到指定设备（配合pin_memory，与计算重叠）

            y_pred = model(X)  # 前向传播，得到预测输出

            loss = loss_fn(y_pred, y)  # 计算损失
            train_loss += loss  # 在GPU上累加损失（张量），避免每批次GPU→CPU传输
            train_acc += accuracy_fn(y_true=y, y_pred=y_pred.argmax(dim=1))  # 累加准确率（张量，无同步）

            optimizer.zero_grad()  # 清空梯度
            loss.backward()  # 反向传播，计算梯度
            optimizer.step()  # 更新参数

        # 计算本epoch的平均损失和平均准确率（每个epoch只做一次GPU→CPU传输）
        train_loss /= len(train_dataloader)
        train_acc /= len(train_dataloader)
        print(f"Train Loss: {train_loss:.5f} | Train Acc: {train_acc:.2f}%")

        # 测试步骤
        model.eval()  # 将模型设为评估模式
        test_loss = 0  # 初始化测试损失
        test_acc = 0  # 初始化测试准确率
        # 禁用梯度计算，提升推理效率
        with torch.inference_mode():
            # 遍历测试数据加载器中的每个批次
            for batch, (X, y) in enumerate(test_dataloader):
                X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)  # 将数据异步移到指定设备（配合pin_memory，与计算重叠）

                y_pred = model(X)  # 前向传播，得到预测输出

                loss = loss_fn(y_pred, y)  # 计算损失
                test_loss += loss  # 累加损失
                test_acc += accuracy_fn(y_true=y, y_pred=y_pred.argmax(dim=1))  # 累加准确率

            # 计算平均测试损失和准确率
            test_loss /= len(test_dataloader)
            test_acc /= len(test_dataloader)
            print(f"Test Loss: {test_loss:.5f} | Test Acc: {test_acc:.2f}%")



    # 将实例化并训练完的模型保存到models目录下（state_dict方式，只保存模型参数）
    model_save_path = os.path.join("models", "CNN_model.pth")
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)  # 确保models目录存在
    torch.save(model.state_dict(), model_save_path)
    print(f"模型已保存至: {os.path.abspath(model_save_path)}")

    # 重新加载模型：先实例化相同结构的模型，再加载保存的参数
    model = FashionMNISTModel(input_channels=1,
        hidden_units=10,
        output_features=len(class_names)
    ).to(device)
    model.load_state_dict(torch.load(model_save_path, map_location=device))
    print(f"模型已从: {os.path.abspath(model_save_path)} 加载")




    """
    用训练好的模型进行预测和评估
    """

    # 1. 在整个测试集上推理一次，同时累计损失、准确率并增量更新混淆矩阵
    confmat = ConfusionMatrix(num_classes=len(class_names), task='multiclass').to(device)  # 混淆矩阵实例，放在GPU上避免每批次搬运标签
    test_loss, test_acc = 0, 0
    model.eval()  # 将模型设置为评估模式
    with torch.inference_mode():  # 禁用梯度计算，提升推理效率
        for X, y in tqdm(test_dataloader, desc="Evaluating"):  # 遍历测试数据并显示进度条
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)  # 将数据异步移到指定设备（配合pin_memory，与计算重叠）

            y_logit = model(X)  # 前向传播，得到logits

            test_loss += loss_fn(y_logit, y)  # 累加损失
            y_pred = y_logit.argmax(dim=1)  # 取最大logit的索引作为预测标签（softmax是单调变换，argmax前可省略）
            test_acc += accuracy_fn(y_true=y, y_pred=y_pred)  # 累加准确率
            confmat.update(y_pred, y)  # 增量更新混淆矩阵，无需保存全部预测结果

        # 计算平均值并打印评估结果（必须在inference_mode块内：累加得到的张量是inference tensor，禁止在块外原地更新）
        test_loss /= len(test_dataloader)
        test_acc /= len(test_dataloader)
        print(f"model: {model.__class__.__name__} | Test Loss: {test_loss:.5f} | Test Acc: {test_acc:.2f}%")

    # 取出最终的混淆矩阵并移回CPU
    confmat_tensor = confmat.compute().cpu()


    # 2. 随机抽取9个测试样本，整批预测并可视化
    random.seed(42)  # 固定随机种子，确保每次抽取的样本一致
    # 只随机抽取索引再按需取图，避免list(test_data)把1万张测试图全部解码一遍（相同种子下选中的样本不变）
    indices = random.sample(range(len(test_data)), k=9)
    samples = [test_data[i] for i in indices]
    test_samples = [sample for sample, _ in samples]
    test_labels = [label for _, label in samples]

    # 9张图整批做一次前向传播，直接得到预测标签（代替逐张循环）
    with torch.inference_mode():
        pred_classes = model(torch.stack(test_samples).to(device)).argmax(dim=1).cpu()

    # 检查预测是否与真实标签一致
    print(f"真实标签: {test_labels}")
    print(f"预测标签: {pred_classes.tolist()}")

    # 可视化预测结果
    plt.figure(figsize=(9, 9))
    for i, sample in enumerate(test_samples):
        plt.subplot(3, 3, i + 1)
        plt.imshow(sample.squeeze(), cmap="gray")  # 去掉颜色通道维度，显示灰度图

        pred_label = class_names[pred_classes[i]]  # 预测标签（例如 "Sandal"）
        truth_label = class_names[test_labels[i]]  # 真实标签（例如 "T-shirt"）

        # 预测正确标题为绿色，预测错误标题为红色
        color = "g" if pred_label == truth_label else "r"
        plt.title(f"Pred: {pred_label} | Truth: {truth_label}", fontsize=10, c=color)
        plt.axis(False)
    plt.show()


    # 3. 可视化混淆矩阵
    fig, ax = plot_confusion_matrix(
        conf_mat=confmat_tensor.numpy(),  # 使用NumPy格式传递混淆矩阵
        class_names=class_names,  # 设置类别名称
        figsize=(10, 7)  # 设置图形大小
    )
    plt.show()  # 在脚本中需要显式调用show()显示图形


# Windows下num_workers>0时，DataLoader的子进程会重新导入本模块，
# 用main()保护可执行代码，防止子进程重复执行训练逻辑导致无限递归
if __name__ == "__main__":
    main()
