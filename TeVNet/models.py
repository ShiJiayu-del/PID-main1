import torch
from torch import nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

class TeVNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=6, args=None):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        smp_model = args.smp_model
        smp_encoder = args.smp_encoder
        smp_encoder_weights = args.smp_encoder_weights
        if smp_encoder_weights == 'None':
            smp_encoder_weights = None
        self.tevnet = getattr(smp, smp_model)(encoder_name=smp_encoder,
                                              encoder_weights=smp_encoder_weights,
                                              in_channels=self.in_channels,
                                              classes=self.out_channels,
                                              )
        
    def forward(self, x):
        preds = self.tevnet(x)
        preds[:,0,:,:] = torch.sigmoid(preds[:,0,:,:])# 通道0：通常对应发射率 (Emissivity, e)，范围限制在 (0, 1)
        preds[:,1,:,:] = F.relu(preds[:,1,:,:])# 通道1：通常对应温度 (Temperature, T)，必须是非负数
        return preds# 剩余通道 (2~5)：对应材质/体积特征 (Volume, V_i)