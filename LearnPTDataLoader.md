# DataLoader

该接口的目的：加载数据集，将Dataset根据batch size大小、是否shuffle等封装成一个Batch Size大小的Tensor，用于后面的训练。

## 包的导入


```python
import torchvision
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
```

## 数据集


```python
#用torchvision中的数据集
test_data = torchvision.datasets.CIFAR10("./data", train=False, transform=torchvision.transforms.ToTensor())
```

## DataLoader构造器


```python
test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=True, num_workers=0, drop_last=True)
```

DataLoader中一般设置的参数:  
* ```dataset```  
数据集  
* ```batch_size```  
批处理参数（每次训练多少）  
* ```shuffle```  
是否刷新  
* ```num_worker```  
工作进程数（windows中>0可能会报错）  
* ```drop_last```  
是否舍弃余数样本

## 实例


```python
# 包的导入
import torchvision
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

# 数据集获取
test_data = torchvision.datasets.CIFAR10("./data", train=False, transform=torchvision.transforms.ToTensor())
# Loader处理
test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=True, num_workers=0, drop_last=True)
# 结果log
writer = SummaryWriter("data_loader_logs")
for epoch in range(2):
    step = 0
    for data in test_loader:
        img, targets = data
        writer.add_images("Epoch: {}".format(epoch), img, step)
        step = step + 1
writer.close()
```