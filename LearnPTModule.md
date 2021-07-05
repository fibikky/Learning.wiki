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