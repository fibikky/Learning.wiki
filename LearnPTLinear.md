# 线性层

## 包的导入


```python
# 线性层的包
from torch.nn import Linear
# 其他需要
import torchvision
from torch import nn
from torch.utils.data import DataLoader
```

## 具体示例


```python
# 获得数据集并load
dataset = torchvision.datasets.CIFAR10("./data", train=False, transform=torchvision.transforms.ToTensor(), download=True)
dataloader = DataLoader(dataset, batch_size=64, drop_last=True)

# 定义神经网络类
class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()
        #定义一个全局线性(Linear)行为linear
        self.linear = Linear(196608, 10)

    def forward(self, x):
        x = self.linear(x)
        return x


# 创建对象
module = MyModule()

# 遍历数据集 进行线性化操作 打印处理后的shape
for data in dataloader:
    img, targets = data
    # 原数据
    print(img.shape)
    # 扁平化后数据
    output = torch.flatten(img)
    print(output.shape)
    # 线性化后数据
    output = module(output)
    print(output.shape)
```