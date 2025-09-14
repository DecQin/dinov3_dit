import torch
import torch.nn as nn
from dinov3.models.vision_transformer import vit_base

REPO_DIR = "/home/jinyuan/dinov3-dits"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DINOv3_Embedder(nn.Module):
    def __init__(self,img_size=28,patch_size=4,channel=1,emb_size=4):
        super().__init__()

        self.patch_size=patch_size  # 4
        self.patch_count=img_size//self.patch_size  # 28//4=7
        self.num_patches=self.patch_count**2  # 7*7=49
        self.channel=channel  # 1
        self.emb_size=emb_size  # 4

        self.dinov3=vit_base()
        pretrained_weights = torch.load(
            "/home/jinyuan/dinov3-dits/align/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
            map_location=device
        )
        # dinov3_vitb16 = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights="/home/jinyuan/dinov3-dits/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")

        # state_dict = pretrained_weights['model']
        state_dict = pretrained_weights
        new_state_dict = {k.replace("backbone.",""): v for k, v in state_dict.items()}

        self.dinov3.load_state_dict(new_state_dict,strict=False)
        self.dinov3_embed_dim=self.dinov3.embed_dim  # 768 标准维度

        self.dinov3.patch_embed.proj = nn.Conv2d(
            in_channels=channel,
            out_channels=self.dinov3_embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0
        )

        self.patch_emb=nn.Linear(
            in_features=self.dinov3_embed_dim,
            out_features=emb_size
        )

        self.patch_pos_emb = nn.Parameter(
            torch.rand(1,self.num_patches,emb_size)
        )
        # frozen backbone
        for param in self.dinov3.parameters():
            param.requires_grad=False

    def forward(self,x):
        if self.channel == 1:
            x.repeat(1, 3, 1, 1)
        # print(f"通道处理后输入：{x.shape}")  # 预期：[5,3,28,28]

        # 补丁嵌入
        x_patch = self.dinov3.patch_embed(x)
        # print(f"patch_embed 输出：{x_patch.shape}")  # 关键！需确认是 [5,768,7,7]
        # if self.dinov3.pos_embed.shape[1] > self.num_patches:
        #     pos_embed = self.dinov3.pos_embed[:, :self.num_patches, :]  # 截断
        # else:
        #     pos_embed = self.dinov3.pos_embed  # 若长度匹配，直接使用
        # x = self.dinov3.pos_drop(x_patch + pos_embed)
        # 情况1：若 patch_embed 输出是 [5,768,7,7]（[B,D,H,W]）→ 转置后展平
        if x_patch.shape == (5, 768, 7, 7):
            B, D, H, W = x_patch.shape
            x_patch = x_patch.permute(0, 2, 3, 1)  # [5,768,7,7]→[5,7,7,768]
            x_patch = x_patch.reshape(B, H*W, D)    # [5,7,7,768]→[5,49,768]
        
        # 情况2：若 patch_embed 输出是 [5,7,7,768]（[B,H,W,D]）→ 直接展平
        elif x_patch.shape == (5, 7, 7, 768):
            B, H, W, D = x_patch.shape
            x_patch = x_patch.reshape(B, H*W, D)    # 直接→[5,49,768]
        
        # print(f"展平后形状：{x_patch.shape}")  # 预期：[5,49,768]

        x = x_patch

        for blk in self.dinov3.blocks:
            x = blk(x)

        tokens = self.dinov3.norm(x)

        x = self.patch_emb(tokens)
        x = x + self.patch_pos_emb  # 叠加位置嵌入

        return x

    # def forward(self, x):
    #     # if self.channel == 1:
    #     #     x=x.repeat(1,3,1,1) # [B,1,H,W]->[B,3,H,W]

    #     tokens=self.dinov3(x)
    #     # print(f"self.dinov3(x) 返回的 tokens 形状：{tokens.shape}")  # 关键：看是[B,D]还是[B,N,D]
    #     x = self.patch_emb(tokens)  # shape: [B, emb_size]
    #     x = x.unsqueeze(1)  # 扩展为[B, 1, emb_size]，与原代码的“补丁数维度”兼容
    
    #     # 若不需要补丁数维度，可直接返回[B, emb_size]，需同步调整后续使用逻辑
    #     # return x  # [B, emb_size]
    
    #     # （可选）若仍需与原“补丁位置嵌入”兼容，需调整pos_emb的形状（原pos_emb是[1, num_patches, emb_size]）
    #     # 这里简化为全局特征的位置嵌入（可删除或修改）
    #     x = x + self.patch_pos_emb[:, :1, :]  # 取pos_emb的第一个位置，匹配[B,1,emb_size]
    #     # patch_tokens=tokens[:, 1:, :] # [B,num_patches,dinov3_embed_dim]

    #     # x=self.patch_emb(patch_tokens) # [B, num_patches, emb_size]
    #     # x = x + self.patch_pos_emb # [B, num_patches, emb_size]

    #     return x

if __name__ == '__main__':
    
    dinov3_emb = DINOv3_Embedder(img_size=28,patch_size=4,channel=1,emb_size=4).to(device)

    x = torch.randn(5, 1, 28, 28).to(device) # [B, C, H, W]
    outputs = dinov3_emb(x)
    print(outputs.shape)  # torch.Size([5, 49, 4])