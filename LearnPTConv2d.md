# 卷积层

## 包的导入


```python
# 卷积层的包
from torch.nn import Conv2d
# 其他需要
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
```

## Conv2d参数

+ in_channels (int) – 输入图像的通道数
+ out_channels (int) – 卷积产生的通道数
+ kernel_size (int or tuple) – 卷积核的大小
+ stride (int or tuple, optional) – 卷积的步长(默认为1)
+ padding (int, tuple or str, optional) – 输入的四周填充(默认为0)
+ padding_mode (string, optional) – 填充模式:'zeros', 'reflect', 'replicate' , 'circular'(默认为'zero')
+ dilation (int or tuple, optional) – 卷积核的元素间距(空洞卷积)(默认为1)
+ groups (int, optional) – 从输入通道到输出通道的阻塞连接数(默认值为1)
+ bias (bool, optional) – 学习偏差(默认值为True)

## 具体示例


```python
# 获得数据集并load
dataset = torchvision.datasets.CIFAR10("./data", train=False, transform=torchvision.transforms.ToTensor(), download=True)
dataloader = DataLoader(dataset, batch_size=64, drop_last=True)

# 定义神经网络类
class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()
        #定义一个全局二维卷积(Conv2d)行为conv1
        self.conv1 = Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=0)

    def forward(self, x):
        x = self.conv1(x)
        return x


# 创建对象
module = MyModule()
# TensorBoard的创建
writer = SummaryWriter("conv2d_logs")
step = 0
# 遍历数据集 进行卷积操作
for data in dataloader:
    img, targets = data
    output = module(img)
    # 输出到TensorBoard
    writer.add_image("input_1", img, step, dataformats='NCHW')
    writer.add_image("output_1", output, step, dataformats='NCHW')
    
    step = step + 1
```

卷积层的使用整理为:  
+ 定义神经网络类
+ 获取数据集
+ 遍历数据集进行卷积
+ 处理卷积结果