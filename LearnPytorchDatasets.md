# torchvision.Datasets

预定义的一些实用Dataset，可以被`DataLoader`加载  
在[这个](http://pytorch.org/vision/stable/datasets.html)网站中提供了很多训练和测试数据集 


```python
# 导入torchvision包
import torchvision
# 定义数据转换方法
dataset_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor()
])

# 以CIFAR10数据集为例，数据集需要的参数在网站中有详细说明
train_set = torchvision.datasets.CIFAR10(root="./data", train=True, transform=dataset_transform, download=True)
test_set = torchvision.datasets.CIFAR10(root="./data", train=False, transform=dataset_transform, download=True)
```

执行上述语句后，将在项目中生成data目录，并下载数据集解压，形成的目录结构类似如下:  
```
/data
    /cifar-10-batches-py
        bathches.meta
        /data_batch_1
        /data_batch_2
        /data_batch_3
        /data_batch_4
        /data_batch_5
        readme.html
        /test_batch
    /cifar-10-python.tar.gz
```
*tips:直接运行代码下载会很慢，并且可能直接下载失败，可以通过迅雷下载tar压缩文件手动创建data目录放入后执行，这样语句只会进行解压缩过程，非常的方便快捷。*