import torch
import torch.nn as nn
from activation.hooks import HookManager, LayerInfo, discover_transformer_layers, select_layers


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x):
        return self.linear(x)


class FakeModel(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.layers = nn.ModuleList([Block() for _ in range(n)])

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


def test_discover_layers():
    m = FakeModel(6)
    layers = discover_transformer_layers(m)
    assert len(layers) == 6
    assert all(isinstance(l, LayerInfo) for l in layers)


def test_select_auto_and_all():
    m = FakeModel(30)
    layers = discover_transformer_layers(m)
    all_ = select_layers(layers, mode="ALL")
    auto = select_layers(layers, mode="AUTO", max_layers=6)
    assert len(all_) == 30
    assert len(auto) == 6


def test_hook_capture_and_removal():
    m = FakeModel(3)
    layers = discover_transformer_layers(m)
    hm = HookManager(layers)
    hm.attach()
    x = torch.randn(1, 4)
    _ = m(x)
    hm.detach()
    buf = hm.buffer
    assert len(buf) == 3
    for li, stats in buf.items():
        assert stats, f"layer {li} captured nothing"
        s = stats[0]
        assert "l2" in s and s["l2"] > 0
