from config import *
from torch.utils.data import DataLoader
from dataset import NuScenes
from diffusion import forward_add_noise
import torch 
from torch import nn 
import os
from dit import DiT

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'  # 数据集

data_root="/path/to/your/nuscenes"  # 替换为实际的数据集根目录路径
train_dataset=NuScenes(data_root, version="v1.0-trainval", is_train=True)
val_dataset=NuScenes(data_root, version="v1.0-trainval", is_train=False)

model=DiT(img_size=256,patch_size=4,channel=3,emb_size=64,label_num=23,dit_num=3,head=4).to(DEVICE)

try:
    model.load_state_dict(torch.load('model.pth'))
except:
    pass

optimzer=torch.optim.Adam(model.parameters(),lr=1e-3)

loss_fn=nn.L1Loss()

# train model

EPOCH=500
BATCH_SIZE=8

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

model.train()

iter_count=0
for epoch in range(EPOCH):
    for imgs, labels in train_dataloader:
        x=imgs*2-1 # 图像的像素范围从[0,1]转换到[-1,1],和噪音高斯分布范围对应
        t=torch.randint(0,T,(imgs.size(0),))  # 为每张图片生成随机t时刻
        y=labels
        
        x,noise=forward_add_noise(x,t) # x:加噪图 noise:噪音
        pred_noise=model(x.to(DEVICE),t.to(DEVICE),y.to(DEVICE))

        loss=loss_fn(pred_noise,noise.to(DEVICE))
        
        optimzer.zero_grad()
        loss.backward()
        optimzer.step()
        
        if iter_count%1000==0:
            print('epoch:{} iter:{},loss:{}'.format(epoch,iter_count,loss))
            torch.save(model.state_dict(),'.model.pth')
            os.replace('.model.pth','model.pth')
        iter_count+=1
