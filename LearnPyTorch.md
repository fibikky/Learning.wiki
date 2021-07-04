# Dataset

## 数据集文件的导入

项目中创建dataset文件目录,在/dataset中放入train文件夹，train中不同训练对象以文件夹形式存在，以文件夹名为识别标签label，以文件夹下的图片内容为训练内容，形成的目录路径结构样例
```
/dataset
    /train
        /ants
        /bees
```

## 包的导入(整体环境已配置)

```python
from torch.utils.data import Dataset
from PIL import Image
import os
```

## 类定义

创建main.py，编写数据集类```Mydata(Dataset)```继承torch工具Dataset 
```python
class MyData(Dataset):
    def __init__(self, root_dir, label_dir):
        self.root_dir = root_dir
        self.label_dir = label_dir
        self.path = os.path.join(self.root_dir, self.label_dir)
        self.img_path = os.listdir(self.path)

    def __getitem__(self, idx):
        img_name = self.img_path[idx]
        img_item_path = os.path.join(self.root_dir, self.label_dir, img_name)
        img = Image.open(img_item_path)
        label = self.label_dir
        return img, label

    def __len__(self):
        return len(self.img_path)
```

在```__init__```方法中，需要```root_dir```、```label_dir```参数  
* ```root_dir```是数据集train的目录路径
* ```label_dir```是训练集合文件夹
* ```os.path.join()```方法  
将两个地址相加，即成为训练图片所在的路径。  
获得路径后还需要将图片文件通过```os.listdir()```方法形成文件列表。
```__init__```方法中定义全局变量
```
        self.root_dir = root_dir#train目录路径
        self.label_dir = label_dir#标签名
        self.path = os.path.join(self.root_dir, self.label_dir)#文件路径
        self.img_path = os.listdir(self.path)#文件列表
```
Mydata类中的```__getitem__```方法通过index引导返回img对象以及label对象标签  
Mydata类中的```__len__```方法用于返回图片数据集的长度 

## 使用类

使用Mydata类的时候只需要定义train路径，数据集标签，然后创建类对象  
例如
```
    root_dir = "dataset/train"
    ants_label_dir = "ants"
    ants_dataset = MyData(root_dir, ants_label_dir)
```
对ants_dataset进行索引取出数据，获得img路径以及label标签名  
例如
```
    img,label = bees_dataset[0]
    img.show()
```

# TensorBoard

## 安装TensorBoard 
```
#Terminal
pip install tensorboard
```

## 包的导入

```python
from torch.utils.tensorboard import SummaryWriter
```

导入失败，因为SummaryWriter存在于tensorboardX(其作为tensorboard的子模块)中因此同样通过pip进行安装:
```
pip install tensorboardX
```

```python
# 再从tensorboardX导入SummaryWriter
from tensorboardX import SummaryWriter
# 其他的包
from PIL import Image
import numpy as np
```

## add_scalar()

```python
writer = SummaryWriter("logs")

# writer.add_image()
# y=2x
for i in range(100):
    writer.add_scalar("y=2x", 2*i, i)

writer.close()
```

```add_scalar(<标题>,<y轴值>,<x轴值>)```  
运行后，会在项目目录生成logs文件夹，打开Terminal运行```tensorboard --logdir=logs```，点击回车，然后访问输出的地址即可看到图标

## add_image()

```python
img_path = "dataset/train/ants/0013035.jpg"
img_PIL = Image.open(img_path)
img_array = np.array(img_PIL)
writer.add_image("test", img_array, 1, dataformats='HWC')
```

```writer.add_image(<标题>,<图像矩阵>,<索引号>,[信息格式])```
先定义图片路径，用PIL库的方法将图片取出，然后利用numpy将图片文件转换成numpy矩阵后调用```writer.add_image()```

# Transforms

## 包的导入

```python
from torchvision import transforms
from PIL import Image
from tensorboardX import SummaryWriter
```

## ToTensor()

```python
img = Image.open("dataset/train/ants/0013035.jpg")
# 创建ToTensor对象
trans_to_tensor = transforms.ToTensor()
# 将PIL格式图片转化为tensor格式
img_tensor = trans_to_tensor(img)
```

## Normalize()

```python
# 创建Normalize对象
trans_norm = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
# 将PIL格式图片Normalize处理
img_norm = trans_norm(img_tensor)
```

```Normalize()```方法是对tensor转化后的图像进行归一化处理，使样本数据范围限制在一定的范围之内，归纳统一样本的统计分布性，从而让后面数据处理的方便，保证程序运行时收敛加快。

## Resize()

```python
# 创建Resize对象
trans_resize = transforms.Resize((512, 512))
# 将PIL格式图片resize
img_resize = trans_resize(img)
```

一般使用中，图片处理过程为将PIL格式图片resize，获得resize后的PIL格式图片再进行totensor转换为resize的totensor格式图片。  
```PIL --resize--> resize PIL --totensor--> resize tensor```  
示例

```python
trans_resize = transforms.Resize((512, 512))
img_resize = trans_resize(img)
img_resize = trans_to_tensor(img_resize)
#最后的img_resize即为经过resize以及totensor转换处理的图片
```

## Compose()

```python
# 创建Resize对象
trans_resize = transforms.Resize((512, 512))
# 创建ToTensor对象
trans_to_tensor = transforms.ToTensor()
# 创建Compose对象
trans_compose = transforms.Compose([trans_resize, trans_to_tensor])
image_resize_2 = trans_compose(img)
```

```Compose()```需要的参数是一个列表，列表数据需要transforms类型，在上面的代码中创建的Compose将PIL格式img进行了resize和totensor的转化，获得结果tensor格式image_resize_2

## RandomCrop()

```python
# 创建RandomCrop对象
trans_random = transforms.RandomCrop((100, 100))
trans_compose_2 = transforms.Compose([trans_random, trans_to_tensor])
for i in range(10):
    img_crop = trans_compose_2(img)
    writer.add_image("RandomCrop2", img_crop, i)
```

```RandomCrop()```方法用于将图片裁切成指定大小随机块，是一个弱化样本数据噪声与增加模型稳定性的方法。
