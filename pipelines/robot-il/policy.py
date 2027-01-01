"""The learned part: a visuomotor policy trained by behaviour cloning with action chunking.

Input: the current camera image (120×160 RGB) and where the hand is (6 numbers).
Output: the next `CHUNK` hand targets (each x, y, z, yaw, gripper). Predicting a short stretch
of the future instead of one step (the idea behind ACT, Zhao et al. 2023) makes the motion
smooth and less sensitive to single bad predictions; at run time overlapping predictions are
averaged ("temporal ensembling").

Network (written for this demo, trained from scratch — no pretrained weights):
Residual CNN (stem + 6 residual blocks) with GroupNorm → spatial soft-argmax (image coordinates of 64 learned
feature points) → concatenated with the hand state → MLP → CHUNK × 5 numbers.
"""

from __future__ import annotations

import layout
import numpy as np
import torch
from torch import nn

CHUNK = 12  # 1.2 s of future hand targets
KEYPOINTS = 64


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = None if stride == 1 and cin == cout else nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return torch.relu(y + (x if self.skip is None else self.skip(x)))


class SpatialSoftmax(nn.Module):
    """Each channel → the (x, y) image position where it responds most, differentiably."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = torch.softmax(x.reshape(b, c, h * w).float(), dim=-1).reshape(b, c, h, w)
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        return torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], dim=1)


class Policy(nn.Module):
    def __init__(self, chunk: int = CHUNK):
        super().__init__()
        self.chunk = chunk
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2, bias=False), nn.GroupNorm(8, 32), nn.ReLU())
        self.body = nn.Sequential(
            Block(32, 32, 1),
            Block(32, 64, 2),
            Block(64, 64, 1),
            Block(64, 128, 2),
            Block(128, 128, 1),
            Block(128, 256, 1),
        )
        self.points = nn.Conv2d(256, KEYPOINTS, 1)
        self.pool = SpatialSoftmax()
        self.state = nn.Sequential(nn.Linear(layout.PROPRIO_DIM, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(2 * KEYPOINTS + 64, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, chunk * layout.ACTION_DIM),
        )
        # normalisation statistics, filled from the training set and saved with the weights
        self.register_buffer("p_mean", torch.zeros(layout.PROPRIO_DIM))
        self.register_buffer("p_std", torch.ones(layout.PROPRIO_DIM))
        self.register_buffer("a_mean", torch.zeros(layout.ACTION_DIM))
        self.register_buffer("a_std", torch.ones(layout.ACTION_DIM))

    def forward(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """image [B, 3, H, W] float 0..1, proprio [B, 6] raw → normalised actions [B, chunk, 5]."""
        x = self.pool(self.points(self.body(self.stem(image - 0.5))))
        s = self.state((proprio - self.p_mean) / self.p_std)
        return self.head(torch.cat([x, s], dim=1)).reshape(-1, self.chunk, layout.ACTION_DIM)

    @torch.inference_mode()
    def predict(self, image_u8: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        """One observation → [chunk, 5] hand targets in world units."""
        dev = self.p_mean.device
        img = torch.from_numpy(image_u8).to(dev).permute(2, 0, 1)[None].float() / 255
        out = self(img, torch.from_numpy(np.asarray(proprio, dtype=np.float32)).to(dev)[None])[0]
        return (out * self.a_std + self.a_mean).float().cpu().numpy()


class TemporalEnsemble:
    """Average every prediction made so far for the current step; older predictions weigh
    exp(−k·age) (ACT's scheme: k > 0 trusts older predictions more, which smooths the motion)."""

    def __init__(self, chunk: int = CHUNK, k: float = 0.1):
        self.chunk, self.k = chunk, k
        self.history: list[tuple[int, np.ndarray]] = []  # (step the chunk starts at, [chunk, 5])

    def add(self, step: int, chunk: np.ndarray) -> np.ndarray:
        self.history.append((step, np.asarray(chunk, dtype=float)))
        self.history = [(s, c) for s, c in self.history if step - s < self.chunk]
        ages = np.array([step - s for s, _ in self.history])
        w = np.exp(-self.k * (ages.max() - ages))  # the oldest prediction has weight 1
        vals = np.stack([c[step - s] for s, c in self.history])
        act = (w[:, None] * vals).sum(0) / w.sum()
        act[4] = 1.0 if act[4] > 0.5 else 0.0
        return act


def chunk_targets(actions: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """[T, 5] actions of one episode → [T, chunk, 5]: for each step the next `chunk` actions,
    the final action repeated past the end (the hand stays where the demonstration stopped)."""
    t = len(actions)
    idx = np.minimum(np.arange(t)[:, None] + np.arange(chunk)[None], t - 1)
    return actions[idx]


def load(path: str, device: str = "cpu") -> Policy:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = Policy(chunk=int(ck["chunk"]))
    model.load_state_dict(ck["state"])
    return model.to(device).eval()
