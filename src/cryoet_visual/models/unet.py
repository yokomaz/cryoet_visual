import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """3D Convolution block: Conv3d + BatchNorm3d + Activation"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        activation: str = "relu",
    ):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm3d(out_channels)

        if activation.lower() == "relu":
            self.act = nn.ReLU(inplace=True)
        elif activation.lower() == "leakyrelu":
            self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        else:
            raise ValueError(f"Unsupported activation: {activation}. Use 'relu' or 'leakyrelu'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class UNet(nn.Module):
    """3D UNet for tomogram processing.

    Architecture (from framework):
    - Encoder: first_conv + 4 depth levels + bottleneck
    - Decoder: 4 depth levels + final conv
    - Optional residual add_last
    """

    def __init__(self, add_last: bool = True, activation: str = "relu"):
        super().__init__()
        self.add_last = add_last
        self.activation = activation.lower()
        act = self.activation

        # ---- Encoder ----
        self.first_conv = ConvBlock(1, 64, kernel_size=3, activation=act)

        # Depth 0
        self.enc_conv_stack_0 = nn.Sequential(
            ConvBlock(64, 64, activation=act),
            ConvBlock(64, 64, activation=act),
            ConvBlock(64, 64, activation=act),
        )
        self.enc_stride_conv_0 = nn.Conv3d(64, 128, kernel_size=2, stride=2)

        # Depth 1
        self.enc_conv_stack_1 = nn.Sequential(
            ConvBlock(128, 128, activation=act),
            ConvBlock(128, 128, activation=act),
            ConvBlock(128, 128, activation=act),
        )
        self.enc_stride_conv_1 = nn.Conv3d(128, 256, kernel_size=2, stride=2)

        # Depth 2
        self.enc_conv_stack_2 = nn.Sequential(
            ConvBlock(256, 256, activation=act),
            ConvBlock(256, 256, activation=act),
            ConvBlock(256, 256, activation=act),
        )
        self.enc_stride_conv_2 = nn.Conv3d(256, 320, kernel_size=2, stride=2)

        # Depth 3
        self.enc_conv_stack_3 = nn.Sequential(
            ConvBlock(320, 320, activation=act),
            ConvBlock(320, 320, activation=act),
            ConvBlock(320, 320, activation=act),
        )
        self.enc_stride_conv_3 = nn.Conv3d(320, 320, kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ConvBlock(320, 320, activation=act),
            ConvBlock(320, 320, activation=act),
        )

        # ---- Decoder ----
        # Depth 3
        self.dec_deconv_3 = nn.ConvTranspose3d(320, 320, kernel_size=2, stride=2)
        self.dec_conv_stack_3 = nn.Sequential(
            ConvBlock(640, 320, activation=act),
            ConvBlock(320, 320, activation=act),
            ConvBlock(320, 320, activation=act),
        )

        # Depth 2
        self.dec_deconv_2 = nn.ConvTranspose3d(320, 256, kernel_size=2, stride=2)
        self.dec_conv_stack_2 = nn.Sequential(
            ConvBlock(512, 256, activation=act),
            ConvBlock(256, 256, activation=act),
            ConvBlock(256, 256, activation=act),
        )

        # Depth 1
        self.dec_deconv_1 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec_conv_stack_1 = nn.Sequential(
            ConvBlock(256, 128, activation=act),
            ConvBlock(128, 128, activation=act),
            ConvBlock(128, 128, activation=act),
        )

        # Depth 0
        self.dec_deconv_0 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec_conv_stack_0 = nn.Sequential(
            ConvBlock(128, 64, activation=act),
            ConvBlock(64, 64, activation=act),
            ConvBlock(64, 64, activation=act),
        )

        # Final conv
        self.final_conv = nn.Conv3d(64, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_ = x

        # Encoder
        x = self.first_conv(x)

        skip_0 = self.enc_conv_stack_0(x)
        x = self.enc_stride_conv_0(skip_0)

        skip_1 = self.enc_conv_stack_1(x)
        x = self.enc_stride_conv_1(skip_1)

        skip_2 = self.enc_conv_stack_2(x)
        x = self.enc_stride_conv_2(skip_2)

        skip_3 = self.enc_conv_stack_3(x)
        x = self.enc_stride_conv_3(skip_3)

        x = self.bottleneck(x)

        # Decoder
        x = self.dec_deconv_3(x)
        x = torch.cat([skip_3, x], dim=1)
        x = self.dec_conv_stack_3(x)

        x = self.dec_deconv_2(x)
        x = torch.cat([skip_2, x], dim=1)
        x = self.dec_conv_stack_2(x)

        x = self.dec_deconv_1(x)
        x = torch.cat([skip_1, x], dim=1)
        x = self.dec_conv_stack_1(x)

        x = self.dec_deconv_0(x)
        x = torch.cat([skip_0, x], dim=1)
        x = self.dec_conv_stack_0(x)

        x = self.final_conv(x)

        if self.add_last:
            x = x + input_

        return x
