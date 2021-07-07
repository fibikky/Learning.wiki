# 序贯模型

Sequential是函数式模型的简略版，为最简单的线性、从头到尾的结构顺序，不分叉，是多个网络层的线性堆叠。  
Keras实现了很多层，包括core核心层，Convolution卷积层、Pooling池化层等非常丰富有趣的网络结构。  
我们可以通过将层的列表传递给Sequential的构造函数，来创建一个Sequential模型。  


```python
import torch
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear, Sequential, Module

# CIFAR-10的神经网络模型
class MyModule(Module):
    def __init__(self):
        super(MyModule, self).__init__()
        self.model1 = Sequential(
            Conv2d(3, 32, 5, padding=2),
            MaxPool2d(2),
            Conv2d(32, 32, 5, padding=2),
            MaxPool2d(2),
            Conv2d(32, 64, 5, padding=2),
            MaxPool2d(2),
            Flatten(),
            Linear(1024, 64),
            Linear(64, 10)
        )

    def forward(self,x):
        x = self.model1(x)
        return x


# 创建对象
module = MyModule()
print(module)
# 利用模拟数据测试
input = torch.ones((64, 3, 32, 32))
output = module(input)
print(output.shape)
```