import torch
import torch.nn as nn
import torch.nn.functional as F

class BackboneNet2_5(nn.Module):
    
    def __init__(self, fastModel=False):
        super().__init__()
        if fastModel:
            self.channel = 128
        else:
            self.channel = 256
        
        self.initialConv = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels =self.channel, kernel_size = 3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            
            nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.EncodeBlocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=3, stride=1, padding=1),
                nn.ReLU()
            ) for _ in range(5)])
        
        self.DecodeBlocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels=self.channel*2, out_channels=self.channel, kernel_size=1,stride=1),
                nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=3, stride=1, padding=1),
                #F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            ) for _ in range(5)])
        
        self.UBlock = nn.Sequential(
            nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
            #F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        )
        if fastModel == False:
            self.HeatConv = nn.Sequential(
                nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=7, stride=1, padding=3),
                nn.ReLU(),
                nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=7, stride=1, padding=3),
                nn.ReLU(),
                nn.Conv2d(in_channels=self.channel, out_channels = 42, kernel_size=7, stride=1, padding=3),
            )
        else:
            self.HeatConv = nn.Sequential(
                nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=self.channel, out_channels = 42, kernel_size=1, stride=1, padding=0),
            )
        
        #self.EncodeBlocks = nn.ModuleList([self.EncodeBlock.deepcopy() for _ in range(5)])
        
        #self.DecodeBlocks = nn.ModuleList([self.DecodeBlock.deepcopy() for _ in range(5)])
    def forward(self, x):
        skipBlocks = []
        
        x = self.initialConv(x)
        
        for block in self.EncodeBlocks:
            skipBlocks.append(x)
            x = block(x)
            
        
        x = self.UBlock(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        
        for i in range(5):
            inputX = torch.cat([x, skipBlocks[-1 * i - 1]], dim=1)
            x = self.DecodeBlocks[i](inputX)
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            
        return self.HeatConv(x)


class Latent2_5(nn.Module):
    def __init__(self, fastBackbone = False):
        super().__init__()
        self.backbone = BackboneNet2_5(fastBackbone)
        self.logBeta = nn.Parameter(
            torch.zeros(1, 21, 1, 1)
        )
        
    def forward(self, x):
        Heatmaps = self.backbone(x)
        Heatmaps = Heatmaps.float()
        
        Batch, _, Height, Width = Heatmaps.shape

        HeatZ = Heatmaps[:, 21:, :, :]
        HeatXY = Heatmaps[:, :21, :, :]
        
        beta = torch.exp(self.logBeta)        

        HeatXY = (HeatXY * beta).flatten(start_dim=2)

        HeatXY = F.softmax(HeatXY, dim=-1)
        HeatXY = HeatXY.reshape(Batch, 21, Height, Width)


        CoordX = torch.arange(
            Width,
            device=HeatXY.device,
            dtype=HeatXY.dtype
        ).reshape(1, 1, 1, Width)

        CoordY = torch.arange(
            Height,
            device=HeatXY.device,
            dtype=HeatXY.dtype
        ).reshape(1, 1, Height, 1)

        PredX = torch.sum(HeatXY * CoordX, dim=(2, 3))
        PredY = torch.sum(HeatXY * CoordY, dim=(2, 3))
        # 각각 (Batch, 21)

        CoordXY = torch.stack([PredX, PredY], dim=-1)
        # (Batch, 21, 2)

        # 4. 위치 확률로 latent depth map을 가중합
        CoordZ = torch.sum(HeatXY * HeatZ, dim=(2, 3))
        
        return CoordXY, CoordZ  # 반드시 필요
