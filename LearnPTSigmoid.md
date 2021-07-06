# 非线性激活层

## 包的导入


```python
# 池化层的包
from torch.nn import Sigmoid
# 其他需要
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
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
        #定义一个全局非线性激活(Sigmoid)行为relu
        self.relu = Sigmoid()

    def forward(self, x):
        x = self.relu(x)
        return x


# 创建对象
module = MyModule()
# TensorBoard的创建
writer = SummaryWriter("relu_logs")
step = 0
# 遍历数据集 进行非线性激活操作
for data in dataloader:
    img, targets = data
    output = module(img)
    # 输出到TensorBoard
    writer.add_image("input", img, step, dataformats='NCHW')
    writer.add_image("output", output, step, dataformats='NCHW')

    step = step + 1

```

非线性激活层即保留大于0的值，即保留特征比较好的值，将特征小于0的值舍去  
卷积后一般先跟非线性激活再跟池化。