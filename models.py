"""Model zoo: a CNN from scratch and ImageNet-pretrained ResNet-50 / EfficientNet-B0 (timm)."""
import torch
import torch.nn as nn
import timm

# ImageNet-1k weights (no Hugging Face login needed). Each family lists URLs in order of preference.
# ResNet-50: the classic torchvision weights (plain cross-entropy recipe, as used in Phase 1 via torchvision).
# The timm "A1" weights are only a fallback: they were trained with a BCE loss and fine-tune poorly at small
# learning rates (in the first Phase 2 run they reached only 0.55 validation macro-F1 at lr 1e-4).
WEIGHT_URLS = {
    "resnet50": ["https://download.pytorch.org/models/resnet50-0676ba61.pth",
                 "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth"],
    "efficientnet_b0": ["https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth"],
}
FAMILIES = ["resnet50", "efficientnet_b0", "cnn_scratch"]


class SmallCNN(nn.Module):
    """Four blocks (32-64-128-256), two 3x3 conv+BN+ReLU each, 2x2 max-pool; GAP; dropout 0.4; linear."""

    def __init__(self, num_classes=6):
        super().__init__()
        layers, c_in = [], 3
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.4)
        self.classifier = nn.Linear(256, num_classes)

    def forward_features(self, x):
        return self.features(x)

    def forward_head(self, f):
        return self.classifier(self.drop(f.mean((2, 3))))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def get_classifier(self):
        return self.classifier


_USED: dict = {}      # family -> URL of the weights actually loaded (logged to MLflow)


def load_imagenet_weights(name: str) -> dict:
    last = None
    for url in WEIGHT_URLS[name]:
        try:
            sd = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False)
            _USED[name] = url
            return sd
        except Exception as e:          # e.g. host blocked -> try the next source
            print(f"could not load {url}: {e}")
            last = e
    raise RuntimeError(f"no ImageNet weights could be downloaded for {name}") from last


def build_model(name: str, num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    if name == "cnn_scratch":
        return SmallCNN(num_classes)
    m = timm.create_model(name, pretrained=False, num_classes=1000)
    if pretrained:
        m.load_state_dict(load_imagenet_weights(name))
    m.reset_classifier(num_classes)
    return m


def forward_all(model, x):
    return model.forward_head(model.forward_features(x))


def count_params(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6
