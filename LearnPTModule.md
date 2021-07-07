# nn.Module

## 包的导入


```python
from torch import nn
```

## 类定义


```python
#需要重写init和forward方法
class Module(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        output = input + 1
        return output
```

例子是对神经网络的简单使用，输入为tensor格式的内容，输出是输入+1。类的使用方法如下


```python
# 创建对象
modul = Module()
# 定义输入tensor数据
x = torch.tensor(1.0)
# 调用获得输出
output = modul(x)
# 打印输出结果
print(output)
```

# 保存和读取模型

+ 保存方法_1:
```python
# 保存模型结构 + 模型参数
torch.save(vgg16,"vgg16_method1.pth")
```
+ 读取方法_1:
```python
model = torch.load("vgg16_method1.pth")
```
+ 保存方法_2:
```python
# 保存模型参数(官方推荐)
torch.save(vgg16.state_dict(),"vgg16_method1.pth")
```
+ 读取方法_2:
```python
vgg16 = torchvision.models.vgg16(pretrained=False)
vgg16.load_state_dict(torch.load("vgg16_method1.pth"))
```