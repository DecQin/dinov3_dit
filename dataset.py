from torch.utils.data import Dataset
from torchvision.transforms.v2 import PILToTensor,Compose
import torchvision
import torch
# from nuscenes.unscenes import nuscenes
import numpy as np
# from PIL import image
import os

# unScenes数据集
# class NuScenes(Dataset):
#     def __init__(self, data_root, version='v1.0-trainval', is_train=True, transform=None):
#         """
#         :param data_root:数据集根目录路径
#         :param version:数据集版本
#         :param is_train:是否为训练集，默认True
#         :param transform:图像转换操作
#         """
#         super().__init__()
#         self.nusc=NuScenes(version=version, data_root=data_root,verbose=True)
#         self.is_train=is_train
#         self.transform=transform if transform else Compose([
#             Resize((256, 256))
#             PILToTensor(),
#             ])
#         self.sample_tokens=[]  # 获取训练集或测试集的样本token
#         if is_train:
#             for sample in self.nusc_sample:
#                 self.sample_tokens.append(sample['token'])
#         else:
#             # 测试集的样本获取逻辑，这里简单假设测试集也从sample中筛选，实际可能不同
#             for sample in self.nusc.sample:
#                 if sample['is_key_frame']:  # 测试集通常使用关键帧，这里仅为示例
#                     self.sample_tokens.append(sample['token'])
        
#     def __len__(self):
#         return len(self.sample_tokens)

#     def __getitem__(self,index):
#         sample_token = self.sample_tokens[index]
#         sample=self.nusc.get('sample',sample_token)
#         # 获取相机图像数据
#         camera_data=self.nusc.get('sample_data', sample['data']['CAM_FRONT'])  # 这里选择前视相机，可按需更换
#         image_path=os.path.join(self.nusc.data_root,camera_data['filename'])
#         img=Image.open(image_path).convert('RGB')
#         img=self.transform(img)/255.0  # 转换为Tensor并归一化到[0，1]

#         # 获取标注信息（简化）
#         annotations=[]
#         for ann_token in sample['anns']:
#             ann=self.nusc.get('sample_annotation', ann_token)
#             # 提取类别信息等，这里简单示例仅记录类别索引
#             category_idx=self.nusc.category[ann['category_token']]['index']
#             annotations.append(category_idx)
#         if len(annotations) == 0:
#             annotations=torch.tensor([], dtype=torch.long)
#         else:
#             annotations=torch.tensor(annotations, dtype=torch.long)

#         return img, annotations



# 手写数字
class MNIST(Dataset):
    def __init__(self,is_train=True):
        super().__init__()
        self.ds=torchvision.datasets.MNIST('./mnist/',train=is_train,download=True)
        self.img_convert=Compose([
            PILToTensor(),
        ])
        
    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self,index):
        img,label=self.ds[index]
        return self.img_convert(img)/255.0,label

# cifar10
class CIFAR10(Dataset):
    def __init__(self,is_train=True):
        super().__init__()
        self.ds=torchvision.datasets.CIFAR10('./cifar/',train=is_train,download=True)
        self.img_convert=Compose([
            PILToTensor(),
        ])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self,index):
        img,label=self.ds[index]
        return self.img_convert(img)/225.0,label  # # 转换为Tensor并归一化到[0,1]（CIFAR-10原始像素值也是0-255）

    
if __name__=='__main__':
    # import matplotlib.pyplot as plt 
    
    # ds=MNIST()
    # # ds = CIFAR10()
    # img,label=ds[0]
    # print(label)
    # plt.imshow(img.permute(1,2,0))
    # # plt.savefig('cifar_sample.png')
    # plt.savefig('mnist_sample.png')
    # 使用示例
    import matplotlib.pyplot as plt
    
    # 替换为你的nuScenes数据集路径
    data_root = "/path/to/your/nuscenes"
    
    # 初始化训练集
    dataset = NuScenesDataset(data_root, is_train=True)
    print(f"数据集大小: {len(dataset)}")
    
    # 读取一个样本并显示
    img_tensor, labels = dataset[0]
    print(f"图像形状: {img_tensor.shape}")  # 应输出 torch.Size([3, 256, 256])
    print(f"标签: {labels[:5]}")  # 打印前5个标签
    
    # 可视化（需将[C,H,W]转为[H,W,C]）
    plt.figure(figsize=(5,5))
    plt.imshow(img_tensor.permute(1, 2, 0))
    plt.axis('off')
    plt.savefig('nuscenes_256_sample.png')
    plt.show()