# 机器学习概览

## 观前提示

请谨慎选择黑色背景，本页面包含大量黑色公式

# 交叉熵

关于样本集的两个概率分布p和q，设p为真实的分布，比如[1, 0, 0]表示当前样本属于第一类，q为拟合的分布，比如[0.7, 0.2, 0.1]。  
按照真实分布p来衡量识别一个样本所需的编码长度的期望，即平均编码长度（**信息熵**）：
![1](https://www.zhihu.com/equation?tex=H%28p%29%3D-%5Csum_%7Bi%3D1%7D%5E%7BC%7D%7Bp%28x_i%29log%28p%28x_i%29%29%7D)  
如果使用拟合分布q来表示来自真实分布p的编码长度的期望，即平均编码长度（**交叉熵**）：
![2](https://www.zhihu.com/equation?tex=H%28p%2C+q%29%3D-%5Csum_%7Bi%3D1%7D%5E%7BC%7D%7Bp%28x_i%29log%28q%28x_i%29%29%7D)  
直观上，用p来描述样本是最完美的，用q描述样本就不那么完美，根据吉布斯不等式，
![3](https://www.zhihu.com/equation?tex=H%28p%2C+q%29+%5Cgeq+H%28p%29)恒成立，当q为真实分布时取等，我们将由q得到的平均编码长度比由p得到的平均编码长度多出的bit数称为**相对熵**，也叫KL散度：  
![4](https://www.zhihu.com/equation?tex=D%28p+%7C%7C+q%29%3DH%28p%2C+q%29+-+H%28p%29+%3D%5Csum_%7Bi%3D1%7D%5E%7BC%7D%7Bp%28x_i%29log%28%5Cfrac%7Bp%28x_i%29%7D%7Bq%28x_i%29%7D%29%7D)  
在机器学习的分类问题中，我们希望缩小模型预测和标签之间的差距，即KL散度越小越好，在这里由于KL散度中的![5](https://www.zhihu.com/equation?tex=H%28p%29)项不变（**在其他问题中未必**），故在优化过程中只需要关注交叉熵就可以了，因此一般使用交叉熵作为损失函数。

## 多分类任务中的交叉熵损失函数
![6](https://www.zhihu.com/equation?tex=Loss%3D-%5Csum_%7Bi%3D0%7D%5E%7BC-1%7D%7By_i+log%28p_i%29%7D%3D+-log%28p_c%29)  
其中 ![公式](https://www.zhihu.com/equation?tex=p%3D%5Bp_0%2C+...%2C+p_%7BC-1%7D%5D) 是一个概率分布，每个元素 ![公式](https://www.zhihu.com/equation?tex=p_i) 表示样本属于第i类的概率； ![公式](https://www.zhihu.com/equation?tex=y%3D%5By_0%2C+...%2C+y_%7BC-1%7D%5D) 是样本标签的onehot表示，当样本属于第类别i时![公式](https://www.zhihu.com/equation?tex=y_i%3D1) ，否则 ![公式](https://www.zhihu.com/equation?tex=y_i%3D0) ;c是样本标签。

## PyTorch中的交叉熵损失函数实现
PyTorch提供了两个类来计算交叉熵，分别是CrossEntropyLoss() 和NLLLoss()  

---
```py
torch.nn.CrossEntropyLoss(
    weight=None,
    ignore_index=-100,
    reduction="mean",
)
```

![公式](https://www.zhihu.com/equation?tex=z%3D%5Bz_0%2C+...%2C+z_%7BC-1%7D%5D) 表示一个样本的**非softmax**输出，c表示该样本的标签，则损失函数公式描述如下，
![1](https://www.zhihu.com/equation?tex=loss%28z%2C+c%29+%3D+-log%28%5Cfrac%7Bexp%28z%5Bc%5D%29%7D%7B%5Csum_%7Bj%3D0%7D%5E%7BC-1%7D%7Bexp%28z%5Bj%5D%29%7D%7D%29+%3D-z%5Bc%5D%2Blog%28%5Csum_%7Bj%3D0%7D%5E%7BC-1%7D%7Bexp%28z%5Bj%5D%29%7D%29)  
如果weight被指定，  
![1](https://www.zhihu.com/equation?tex=loss%28z%2C+c%29++%3Dw+%5Ccdot+%28-z%5Bc%5D%2Blog%28%5Csum_%7Bj%3D0%7D%5E%7BC-1%7D%7Bexp%28z%5Bj%5D%29%7D%29%29)  
其中，![1](https://www.zhihu.com/equation?tex=w%3Dweight%5Bc%5D+%5Ccdot+1%5C%7Bc%5Cne+ignore%5C_index%5C%7D)

```py
import torch
import torch.nn as nn

model = nn.Linear(10, 3)
criterion = nn.CrossEntropyLoss()

x = torch.randn(16, 10)
y = torch.randint(0, 3, size=(16,))  # (16, )
logits = model(x)  # (16, 3)

loss = criterion(logits, y)
```

---

```py
torch.nn.NLLLoss(
    weight=None,
    ignore_index=-100,
    reduction="mean",
)
```
![公式](https://www.zhihu.com/equation?tex=a%3D%5Ba_0%2C+...%2C+a_%7BC-1%7D%5D) 表示一个样本对每个类别的对数似然（log-probabilities），c表示该样本的标签，损失函数公式描述如下，  
![1](https://www.zhihu.com/equation?tex=loss%28a%2C+c%29+%3D+-w+%5Ccdot+a%5Bc%5D+%3D+-w+%5Ccdot+log%28p_c%29)  
其中，![1](https://www.zhihu.com/equation?tex=w%3Dweight%5Bc%5D+%5Ccdot+1%5C%7Bc%5Cne+ignore%5C_index%5C%7D)
```py
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(10, 3),
    nn.LogSoftmax()
)
criterion = nn.NLLLoss()

x = torch.randn(16, 10)
y = torch.randint(0, 3, size=(16,))  # (16, )
out = model(x)  # (16, 3)

loss = criterion(out, y)
```
---
* `torch.nn.CrossEntropyLoss`在一个类中组合了`nn.LogSoftmax`和`nn.NLLLoss`
This criterion combines `nn.LogSoftmax()` and `nn.NLLLoss()` in one single class. The input is expected to contain scores for each class.