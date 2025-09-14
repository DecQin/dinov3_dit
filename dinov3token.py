import torch
import torch.nn as nn
import math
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
            "/home/jinyuan/dinov3-dits/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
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
        
        # flatten
        # if x_patch.shape == (300, 7, 7, 768):
        B, H, W, D = x_patch.shape
        x_patch = x_patch.reshape(B, H*W, D)    # 直接→[5,49,768]
        
        # print(f"展平后形状：{x_patch.shape}")  # 预期：[5,49,768]

        x = x_patch

        for blk in self.dinov3.blocks:
            x = blk(x)
            # print(x.shape)

        # print(f"after blocks:{x.shape}")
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

class PatchExpand2x(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv=nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x):  # [B, H, W, C]
        x=x.permute(0, 3, 1, 2)  # [B, C, H, W]
        x=self.conv(x)   # [B, out, C, H. W]
        return x.permute(0, 2, 3, 1)  # [B, 2H, 2W, out_C]

class ResBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        self.norm=nn.LayerNorm(dim)
        self.fc1=nn.Linear(dim, int(dim*mlp_ratio))
        self.act=nn.GELU()
        self.fc2=nn.Linear(int(dim*mlp_ratio), dim)

    def forward(self,x):
        return x + self.fc2(self.act(self.fc1(self.norm(x))))

class DinoTo2D(nn.Module):
    """
    input:DINOv3 patch_token [B, N, 768] N=H/16*W/16
    output:2D特征图 [B, C_out, H/4, W/4]
    """
    def __init__(self, input_dim=768, output_dim=320, target_hw=64):
        super().__init__()
        self.target_hw = target_hw        # 64 对应 256→H/4
        # 先投影到较低维
        self.proj = nn.Linear(input_dim, 512)
        # 反 patch 化：N×512 → (H/16, W/16, 512)
        # 两次 2×上采样 → (H/4, W/4, 320)
        self.expand1 = PatchExpand2x(512, 384)
        self.res1  = ResBlock(384)
        self.expand2 = PatchExpand2x(384, output_dim)
        self.res2  = ResBlock(output_dim)

    def forward(self, token):                       # [B, N, 768]
        B, N, _ = token.shape
        H16 = W16 = int(math.sqrt(N))               # 16× down
        x = self.proj(token)                        # [B, N, 512]
        x = x.reshape(B, H16, W16, 512)             # [B, H/16, W/16, 512]

        x = self.expand1(x)                         # [B, H/8, W/8, 384]
        x = self.res1(x)
        x = self.expand2(x)                         # [B, H/4, W/4, 320]
        x = self.res2(x)
        return x.permute(0, 3, 1, 2).contiguous()   # → [B, 320, H/4, W/4]

# def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
#     """
#     grid_size: int 或 (int, int)
#     返回：[grid_size*grid_size, embed_dim]  numpy array
#     """
#     if isinstance(grid_size, int):
#         grid_size = (grid_size, grid_size)
#     grid_h = torch.arange(grid_size[0], dtype=torch.float32)
#     grid_w = torch.arange(grid_size[1], dtype=torch.float32)
#     grid = torch.stack(torch.meshgrid(grid_w, grid_h, indexing='xy'), dim=0)  # [2, H, W]
#     grid = grid.reshape([2, 1, grid_size[0], grid_size[1]])
#     pos_embed = torch.nn.functional.interpolate(
#         grid, size=(grid_size[0], grid_size[1]), mode='bicubic', align_corners=False)
#     # 这里直接调用 timm 实现即可，为简洁给出核心逻辑
#     from timm.layers import resample_abs_pos_embed
#     emb = resample_abs_pos_embed(None, (grid_size[0], grid_size[1]), num_pos_feats=embed_dim)
#     return emb.flatten(1).permute(1, 0)   # [H*W, embed_dim]

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    返回: [grid_size*grid_size, embed_dim] 的 numpy 数组
    """
    if isinstance(grid_size, int):
        grid_size = (grid_size, grid_size)

    # 1. 生成网格坐标 [0,1]
    grid_h = torch.arange(grid_size[0], dtype=torch.float32)
    grid_w = torch.arange(grid_size[1], dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(grid_w, grid_h, indexing='xy'))  # [2, H, W]

    # 2. 归一化到 [-1,1]
    grid = grid.reshape([2, 1, grid_size[0], grid_size[1]])
    grid[0] = grid[0] / (grid_size[1] - 1) * 2.0 - 1.0
    grid[1] = grid[1] / (grid_size[0] - 1) * 2.0 - 1.0

    # 3. 计算 sin-cos 位置编码
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # [H*W, D/2]
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # [H*W, D/2]
    pos_embed = torch.cat([emb_h, emb_w], dim=1)                         # [H*W, D]

    return pos_embed.numpy()   # 与 buffer 初始化兼容


def _get_1d_sincos_pos_embed_from_grid(embed_dim, grid):
    """
    embed_dim: 输出维度
    grid:      [H, W]  已经被 flatten 成 [H*W]
    """
    assert embed_dim % 2 == 0
    grid = grid.reshape(-1)                  # [H*W]
    num_pos = grid.shape[0]
    omega = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega                # 1/D^(2i/d)

    grid = grid.unsqueeze(1)                 # [H*W, 1]
    omega  = omega.unsqueeze(0)              # [1, embed_dim//2]

    angles = grid * omega                    # [H*W, embed_dim//2]
    pos_embed = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    return pos_embed

class DinoNoiseFusion(nn.Module):
    def __init__(self, img_size, patch_size, dino_out_ch=320, noise_ch=3, emb_size=768):
        super().__init__()
        self.img_size   = img_size
        self.hw         = img_size // 4          # 64 for 256
        self.dino2d     = DinoTo2D(768, dino_out_ch, self.hw)
        # 把 320+3 映射回 DiT 需要的 emb_size
        self.proj = nn.Conv2d(dino_out_ch + noise_ch, emb_size, kernel_size=1)
        # 2D sin-cos pos embed
        self.pos_embed = nn.Parameter(torch.zeros(1, emb_size, self.hw, self.hw))
        self._init_pos_emb()

    def _init_pos_emb(self):
        pe = get_2d_sincos_pos_embed(self.pos_embed.shape[1], self.hw)  # [H*W, C]
        pe = torch.from_numpy(pe).float()
        pe = pe.reshape(self.hw, self.hw, -1).permute(2, 0, 1)         # [C, H, W]
        self.pos_embed.data.copy_(pe.unsqueeze(0))

    def forward(self, noise, dino_token):
        """
        noise:       [B, 3, H, W]   原图尺寸
        dino_token:  [B, N, 768]    DINO patch token
        return:      [B, emb_size, H/4, W/4]  拉平前
        """
        feat_map = self.dino2d(dino_token)                       # [B, 320, H/4, W/4]
        noise_ds = F.interpolate(noise, scale_factor=0.25, mode='bilinear', align_corners=False)
        fused    = torch.cat([noise_ds, feat_map], dim=1)        # [B, 323, H/4, W/4]
        fused    = self.proj(fused)                              # [B, emb_size, H/4, W/4]
        fused    = fused + self.pos_embed
        return fused

if __name__ == '__main__':
    
    dinov3_emb = DINOv3_Embedder(img_size=28,patch_size=4,channel=1,emb_size=4).to(device)

    x = torch.randn(5, 1, 28, 28).to(device) # [B, C, H, W]
    outputs = dinov3_emb(x)
    print(outputs.shape)  # torch.Size([5, 49, 4])