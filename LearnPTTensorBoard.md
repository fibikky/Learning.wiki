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