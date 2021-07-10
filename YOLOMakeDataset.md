# 打标工具 `LabelImg`
![这里应当有张图](https://github.com/FiveBigGuys/Learning/raw/main/images/UI_labelImg.jpg)

## 开始打标前

1. 点击`Open Dir`打开你存放图片的目录；
1. 点击`Change Save Dir`选择你将要保存图片标记数据的目录；
1. 点击`Save`下面的那个按钮，将数据保存格式切换为`YOLO`；
1. 开始您的图片标记之旅。

## 开始打标

* 按W开始画框；
* 进入画框模式后，按一次`ctrl`可解除或启用正方形约束；
* 画框两点选出后，选择或输入标记的名称；
* 按下`ctrl+s`保存（没保存会提醒你）；
* 按`A`或`D`快速切换至上一张或下一张图片；
* `D`到图片不变化时打标结束。

# 开始制作数据集

1. 创建一个文件夹，此处称为`wow`，路径为`./dataset/wow`，`./dataset`表示`yolo根目录`下的`dataset文件夹`
1. 创建如下目录：
> wow/images/train  
> wow/images/val  
> wow/labels/train  
> wow/labels/val
1. wow/images文件夹中，将图片按照9:1的比例放入train中val中；
1. wow/labels文件夹中，根据上一步骤中放置的图片，将标记文件放入train和val中；
1. 在`yolo目录`中的`data文件夹`内创建`wow.yaml`，其内容如下（必须位于`yolo根目录`的`data目录`中）：
> train: ./datasets/wow/images/train/ #训练目录  
> val: ./datasets/wow/images/val/ #验证目录  
> nc: 2  #类别数  
> names: [ 'this is wow','this is wow2' ]  #类别名字
1. 运行`train.py`，建议使用`*.bat`文件，内容如下  
（使用`yolov5s模型`时，以下家用电脑RAM 8GB，GPU 4GB达到满载，超算平台请移步至超算篇）：
> python train.py --data=wow.yaml --batch-size=12 --workers=0 --epochs=100
