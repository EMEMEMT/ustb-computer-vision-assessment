import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5):
        super().__init__()
        hidden = max(1, int(c2 * e))
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(hidden, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3(nn.Module):
    def __init__(self, c1, c2, n=1):
        super().__init__()
        hidden = max(1, c2 // 2)
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(c1, hidden, 1, 1)
        self.cv3 = Conv(hidden * 2, c2, 1, 1)
        self.m = nn.Sequential(*(Bottleneck(hidden, hidden) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        hidden = c1 // 2
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(hidden * 4, c2, 1, 1)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), dim=1))


class Backbone(nn.Module):
    def __init__(self, depth=1):
        super().__init__()
        self.stem = Conv(3, 32, 6, 2, 2)
        self.down1 = Conv(32, 64, 3, 2)
        self.c3_1 = C3(64, 64, depth)
        self.down2 = Conv(64, 128, 3, 2)
        self.c3_2 = C3(128, 128, depth + 1)
        self.down3 = Conv(128, 256, 3, 2)
        self.c3_3 = C3(256, 256, depth + 1)
        self.down4 = Conv(256, 512, 3, 2)
        self.c3_4 = C3(512, 512, depth)
        self.sppf = SPPF(512, 512)

    def forward(self, x):
        x = self.stem(x)
        x = self.c3_1(self.down1(x))
        p3 = self.c3_2(self.down2(x))
        p4 = self.c3_3(self.down3(p3))
        p5 = self.sppf(self.c3_4(self.down4(p4)))
        return p3, p4, p5


class Neck(nn.Module):
    def __init__(self):
        super().__init__()
        self.lat5 = Conv(512, 256, 1, 1)
        self.c3_4 = C3(512, 256, 1)
        self.lat4 = Conv(256, 128, 1, 1)
        self.c3_3 = C3(256, 128, 1)
        self.down4 = Conv(128, 128, 3, 2)
        self.c3_pan4 = C3(384, 256, 1)
        self.down5 = Conv(256, 256, 3, 2)
        self.c3_pan5 = C3(512, 512, 1)

    def forward(self, p3, p4, p5):
        n5 = self.lat5(p5)
        n4 = self.c3_4(torch.cat((F.interpolate(n5, scale_factor=2, mode="nearest"), p4), 1))
        n4_lat = self.lat4(n4)
        n3 = self.c3_3(torch.cat((F.interpolate(n4_lat, scale_factor=2, mode="nearest"), p3), 1))
        o4 = self.c3_pan4(torch.cat((self.down4(n3), n4), 1))
        o5 = self.c3_pan5(torch.cat((self.down5(o4), n5), 1))
        return n3, o4, o5


class Detect(nn.Module):
    # Anchor order: small, medium, large; values are in pixels for the input image.
    def __init__(self, nc=10):
        super().__init__()
        self.nc = nc
        self.no = nc + 5
        self.na = 3
        self.stride = torch.tensor([8., 16., 32.])
        self.anchors = torch.tensor([
            [[10., 13.], [16., 30.], [33., 23.]],
            [[30., 61.], [62., 45.], [59., 119.]],
            [[116., 90.], [156., 198.], [373., 326.]],
        ])
        self.m = nn.ModuleList([
            nn.Conv2d(128, self.na * self.no, 1),
            nn.Conv2d(256, self.na * self.no, 1),
            nn.Conv2d(512, self.na * self.no, 1),
        ])

    def forward(self, features):
        outputs = []
        for i, x in enumerate(features):
            x = self.m[i](x)
            bs, _, ny, nx = x.shape
            x = x.view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            outputs.append(x)
        return outputs


class YOLOv5(nn.Module):
    def __init__(self, nc=10):
        super().__init__()
        self.nc = nc
        self.backbone = Backbone()
        self.neck = Neck()
        self.detect = Detect(nc)
        self._initialize_biases()

    def _initialize_biases(self):
        for conv, stride in zip(self.detect.m, self.detect.stride):
            b = conv.bias.view(self.detect.na, -1)
            stride_value = float(stride)
            b.data[:, 4] += torch.log(torch.tensor(8.0 / (640.0 / stride_value) ** 2))
            b.data[:, 5:] += torch.log(torch.tensor(0.6 / max(self.nc, 1)))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

    def forward(self, x):
        p3, p4, p5 = self.backbone(x)
        features = self.neck(p3, p4, p5)
        return self.detect(features)


if __name__ == "__main__":
    model = YOLOv5(10)
    y = model(torch.zeros(1, 3, 640, 640))
    print([tuple(v.shape) for v in y])
