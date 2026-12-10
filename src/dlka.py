import torch
import torch.nn as nn
import torchvision
from ultralytics.nn.modules.conv import Conv


class D_LKA(nn.Module):
    """Deformable Large Kernel Attention (D-LKA) module for non-rigid hand deformation modeling."""

    def __init__(self, c1: int):
        super().__init__()
        self.proj_1 = Conv(c1, c1, k=1)

        # Offset generator for 3x3 deformable convolution
        self.offset_conv = nn.Conv2d(c1, 18, kernel_size=3, padding=1)
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

        # Depthwise deformable convolution (3x3)
        self.dcn = torchvision.ops.DeformConv2d(c1, c1, kernel_size=3, padding=1, groups=c1)

        # Depthwise dilated convolution (kernel=5, padding=6, dilation=3)
        self.dw_d_conv = Conv(c1, c1, k=5, s=1, p=6, g=c1, d=3)

        # Pointwise convolution (1x1)
        self.pw_conv = Conv(c1, c1, k=1)

        # Output projection layer
        self.proj_2 = Conv(c1, c1, k=1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        attn = self.proj_1(x)
        offset = self.offset_conv(attn)
        attn = self.dcn(attn, offset)
        attn = self.dw_d_conv(attn)
        attn = self.pw_conv(attn)
        x = identity * attn
        x = self.proj_2(x)
        return x
