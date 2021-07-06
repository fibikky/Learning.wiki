# 池化层

## 包的导入


```python
# 池化层的包
from torch.nn import MaxPool2d
# 其他需要
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
```

## MaxPool2d参数

+ kernel_size – 最大池化窗口大小
+ stride – 池化的步长(默认为1)
+ padding – 输入的两侧隐式零填充(默认为0)
+ dilation – 池化核的元素间距(空洞)(默认为1)
+ return_indices – 如果为True，将返回最大索引以及输出。适用于`torch.nn.maxunpol2d`以后版本
+ ceil_mode – 如果为True，将使用ceil而不是floor来计算输出形状

## 具体示例


```python
# 获得数据集并load
dataset = torchvision.datasets.CIFAR10("./data", train=False, transform=torchvision.transforms.ToTensor(), download=True)
dataloader = DataLoader(dataset, batch_size=64, drop_last=True)

# 定义神经网络类
class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()
        #定义一个全局二维池化(MaxPool2d)行为pool
        self.pool = MaxPool2d(kernel_size=3, stride=1, padding=0)

    def forward(self, x):
        x = self.pool(x)
        return x


# 创建对象
module = MyModule()
# TensorBoard的创建
writer = SummaryWriter("maxpool2d_logs")
step = 0
# 遍历数据集 进行池化操作
for data in dataloader:
    img, targets = data
    output = module(img)
    # 输出到TensorBoard
    writer.add_image("input_2", img, step, dataformats='NCHW')
    writer.add_image("output_2", output, step, dataformats='NCHW')

    step = step + 1
```