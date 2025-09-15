import torch.nn as nn
from torch.hub import load_state_dict_from_url
from torchvision.models import resnet50

model_urls = {
    "resnet50": "https://download.pytorch.org/models/resnet50-19c8e357.pth"
}

class ResNet(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNet, self).__init__()
        self.resnet = self._load_resnet50(pretrained=True)

        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

    def _load_resnet50(self, pretrained=True):
        model = resnet50(pretrained=False)
        if pretrained:
            state_dict = load_state_dict_from_url(model_urls["resnet50"], progress=True)
            model.load_state_dict(state_dict, strict=False)
        return model