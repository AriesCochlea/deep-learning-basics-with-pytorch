当初学习的一些非常基础的AI入门课知识，代码的大部分都由AI辅助生成，可直接在本地运行（数据集很小，运行时间很短）。

重难点是手撕Transformer。以下内容由AI生成，一个字都没改：

# PyTorch Deep Learning Basics

基于 PyTorch 的深度学习学习代码，从张量操作和基本训练流程出发，逐步学习多层感知机、卷积神经网络与 Transformer。

代码配有中文注释，重点关注数据处理、模型结构、训练与评估过程，以及张量形状在各个环节中的变化。

## 内容顺序

| 顺序 | 脚本 | 主要内容 |
|---|---|---|
| 01 | `0.1 LinearRegression.py` | 线性回归、损失函数、梯度更新、可视化与模型保存加载 |
| 02 | `0.2 Multi-Classification.py` | 合成数据上的四分类、MLP、交叉熵损失与准确率评估 |
| 03 | `0.3 CNN.py` | 使用 CNN 完成 FashionMNIST 分类 |
| 04 | `0.4 Transformer.py` | 搭建编码器—解码器 Transformer，完成德语到英语的翻译实验 |

## Transformer 示例

使用 OPUS Books 德英平行语料，包含：

- BPE 分词器训练与特殊标记处理
- 序列填充、位置编码与注意力掩码
- 自注意力、交叉注意力与前馈网络
- 编码器与解码器的组合
- 忽略填充位置的损失与准确率计算

默认使用较小的模型和部分数据，便于理解与实验，翻译质量不作为项目的主要目标。

## 安装依赖

主要依赖：

```bash
pip install torch torchvision numpy matplotlib scikit-learn tqdm torchmetrics mlxtend datasets tokenizers huggingface_hub
```

如需使用 NVIDIA GPU，请根据本机环境安装适配的 PyTorch。

## 运行示例

在仓库根目录执行，例如：

```bash
python "0.1 LinearRegression.py"
python "0.2 Multi-Classification.py"
python "0.3 CNN.py"
python "0.4 Transformer.py"
```

各脚本独立运行，无需先运行前面的示例。

- CNN 和 Transformer 示例首次运行需要联网下载数据，遇到下载失败需要先删除下载内容再重新进行下载。
- 部分脚本会弹出绘图窗口，关闭窗口后继续执行。
- 数据、模型权重和分词器文件会按脚本设置写入当前工作目录。

## 仓库定位

这是个人深度学习学习与实践记录，以理解原理和训练流程为主。
