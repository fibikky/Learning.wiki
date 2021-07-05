# Dataset
An abstract class representing a `Dataset`.

All datasets that represent a map from keys to data samples should subclass it. All subclasses should overwrite `__getitem__`, supporting fetching a data sample for a given key. Subclasses could also optionally overwrite `__len__`, which is expected to return the size of the dataset by many `~torch.utils.data.Sampler` implementations and the default options of `~torch.utils.data.DataLoader`.
*`~torch.utils.data.DataLoader` by default constructs a index sampler that yields integral indices.  To make it work with a map-style dataset with non-integral indices/keys, a custom sampler must be provided.*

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