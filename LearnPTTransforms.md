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