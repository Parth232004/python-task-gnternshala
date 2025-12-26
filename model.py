import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        # Channel Attention
        self.channel_avg = nn.AdaptiveAvgPool2d(1)
        self.channel_max = nn.AdaptiveMaxPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        # Spatial Attention
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Channel Attention
        avg_out = self.channel_fc(self.channel_avg(x))
        max_out = self.channel_fc(self.channel_max(x))
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att

        # Spatial Attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_in = torch.cat([avg_out, max_out], dim=1)
        spatial_att = self.sigmoid(self.spatial_conv(spatial_in))
        x = x * spatial_att
        return x

class CBAMEfficientNet(nn.Module):
    def __init__(self, model_name='efficientnet-b0', num_classes=1000):
        super(CBAMEfficientNet, self).__init__()
        self.base_model = EfficientNet.from_pretrained(model_name)
        # Get the features
        self.features = self.base_model.extract_features
        # Add CBAM to each block, but for simplicity, add after the last conv
        # To properly integrate, we need to modify the MBConv blocks
        # For this implementation, we'll add CBAM after the features extraction
        self.cbam = CBAM(1280)  # EfficientNet-b0 has 1280 channels at the end
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Example usage
if __name__ == "__main__":
    model = CBAMEfficientNet()
    print(model)