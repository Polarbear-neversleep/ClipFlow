import torch
from torch import nn

class Dice(nn.Module):
    """DIN data-adaptive activation with learned negative-side slopes."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.BatchNorm1d(width, affine=False)
        self.alpha = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        gate = self.norm(x.reshape(-1, x.shape[-1])).sigmoid().reshape_as(x)
        return (gate + self.alpha * (1. - gate)) * x


def mlp(width, activation=nn.ReLU):
    return nn.Sequential(nn.Linear(width, 128), activation(), nn.Dropout(.1),
                         nn.Linear(128, 64), nn.ReLU())


class LocalActivation(nn.Module):
    """Score each (candidate, historical item) pair without a softmax over history."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4 * width, 32), Dice(32),
                                    nn.Linear(32, 16), Dice(16), nn.Linear(16, 1))

    def forward(self, item, history, weights):
        candidate = item[:, None, :].expand_as(history)
        pair = torch.cat((candidate, history, candidate - history, candidate * history), dim=-1)
        coefficients = self.layers(pair).squeeze(-1) * (weights > 0)
        return (coefficients[..., None] * history).sum(dim=1)
