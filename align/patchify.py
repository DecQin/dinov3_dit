from torch import nn
import torch

class Patch_Embbeder(nn.Module):
    def __init__(self,img_size,patch_size,channel,emb_size):
        super().__init__()

        self.patch_size=patch_size
        self.patch_count=img_size//self.patch_size
        self.channel=channel

        self.conv=nn.Conv2d(in_channels=channel,out_channels=channel*patch_size**2,kernel_size=patch_size,padding=0,stride=patch_size)
        self.patch_emb=nn.Linear(in_features=channel*patch_size**2,out_features=emb_size)
        self.patch_pos_emb=nn.Parameter(torch.rand(1, self.patch_count**2,emb_size))

    def forward(self,x):

        # patch emb
        x=self.conv(x) # (batch,new_channel,patch_count,patch_count)
        x=x.permute(0,2,3,1) # (batch,batch_count,patch_count,new_channel)
        x=x.view(x.size(0),self.patch_count*self.patch_count,x.size(3)) # (batch,batch_count**2,new_channel)

        x=self.patch_emb(x) # (batch.batch_count**2,emb_size)
        x=x+self.patch_pos_emb # (batch,patch_count**2,emb_size)

        return x

if __name__ =='__main__':
    pe=Patch_Embbeder(img_size=28,patch_size=4,channel=1,emb_size=4)
    x=torch.rand(5,1,28,28)
    outputs=pe(x)
    print(outputs.shape) # torch.Size([5, 49, 4])