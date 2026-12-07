
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import (
    resnet34,
    ResNet34_Weights
)


# ==========================================
# 1. Decoder Convolution Block
# ==========================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


# ==========================================
# 2. Decoder Upsampling Block
# ==========================================

class DecoderBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.conv = ConvBlock(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat(
            [x, skip],
            dim=1
        )

        return self.conv(x)


# ==========================================
# 3. ResNet34 U-Net
# ==========================================

class ResNet34UNet(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        weights = (
            ResNet34_Weights.DEFAULT
            if pretrained
            else None
        )

        encoder = resnet34(
            weights=weights
        )

        # Encoder
        self.encoder0 = nn.Sequential(
            encoder.conv1,
            encoder.bn1,
            encoder.relu
        )

        self.pool = encoder.maxpool

        self.encoder1 = encoder.layer1
        self.encoder2 = encoder.layer2
        self.encoder3 = encoder.layer3
        self.encoder4 = encoder.layer4

        # Decoder
        self.decoder1 = DecoderBlock(
            512, 256, 256
        )

        self.decoder2 = DecoderBlock(
            256, 128, 128
        )

        self.decoder3 = DecoderBlock(
            128, 64, 64
        )

        self.decoder4 = DecoderBlock(
            64, 64, 32
        )

        # Final segmentation layer
        self.head = nn.Sequential(

            nn.Conv2d(
                32, 16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                16, 1,
                kernel_size=1
            )
        )

    def forward(self, x):

        input_size = x.shape[-2:]

        # Encoder
        e0 = self.encoder0(x)
        e1 = self.encoder1(self.pool(e0))
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        # Decoder + Skip Connections
        d1 = self.decoder1(e4, e3)
        d2 = self.decoder2(d1, e2)
        d3 = self.decoder3(d2, e1)
        d4 = self.decoder4(d3, e0)

        logits = self.head(d4)

        logits = F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        return logits

    # ======================================
    # Patient-Specific Fine-tuning 준비
    # ======================================

    def encoder_modules(self):

        return [
            self.encoder0,
            self.encoder1,
            self.encoder2,
            self.encoder3,
            self.encoder4
        ]

    def freeze_encoder(self):

        for module in self.encoder_modules():

            for param in module.parameters():
                param.requires_grad = False

            module.eval()

    def set_encoder_eval(self):

        for module in self.encoder_modules():
            module.eval()

    def unfreeze_encoder(self):

        for module in self.encoder_modules():

            for param in module.parameters():
                param.requires_grad = True

            module.train()


# ==========================================
# 4. Parameter Count
# ==========================================

def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable
