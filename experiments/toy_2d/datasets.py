"""The seven two-dimensional datasets used in the VTV-FM paper."""

import math
from typing import Callable

import numpy as np
import torch


def _normalize(points: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
    points = points - points.mean(dim=0, keepdim=True)
    points = points / points.abs().max().clamp_min(1e-8) * 2.0
    if noise:
        points = points + noise * torch.randn_like(points)
    return points[torch.randperm(points.shape[0])]


# The 142-point Datasaurus Dozen dinosaur data.
_DINOSAUR = np.array([
    [55.3846,97.1795],[51.5385,96.0256],[46.1538,94.4872],[42.8205,91.4103],
    [40.7692,88.3333],[38.7179,84.8718],[35.6410,79.8718],[33.0769,77.5641],
    [28.9744,74.4872],[26.1538,71.4103],[23.0769,66.4103],[22.3077,61.7949],
    [22.3077,57.1795],[23.3333,52.9487],[25.8974,51.0256],[29.4872,51.0256],
    [32.8205,51.0256],[35.3846,51.4103],[40.2564,51.4103],[44.1026,52.9487],
    [46.6667,54.1026],[50.0000,55.2564],[53.0769,55.6410],[56.6667,56.0256],
    [59.2308,57.9487],[61.2821,62.1795],[61.5385,66.4103],[61.7949,69.1026],
    [57.4359,55.2564],[54.8718,49.8718],[52.5641,46.0256],[48.2051,38.3333],
    [49.4872,42.1795],[51.0256,44.1026],[45.3846,36.4103],[42.8205,32.5641],
    [38.7179,31.4103],[35.1282,30.2564],[32.5641,32.1795],[30.0000,36.7949],
    [33.5897,41.4103],[36.6667,45.6410],[38.2051,49.1026],[29.7436,36.0256],
    [29.7436,32.1795],[30.0000,29.1026],[32.0513,26.7949],[35.8974,25.2564],
    [41.0256,25.2564],[44.1026,25.6410],[47.1795,28.7180],[49.4872,31.4103],
    [51.5385,34.8718],[53.5897,37.5641],[55.1282,40.6410],[56.6667,42.1795],
    [59.2308,44.4872],[62.3077,46.0256],[64.8718,46.7949],[67.9487,47.9487],
    [70.5128,53.7180],[71.5385,60.6410],[71.5385,64.4872],[69.4872,69.4872],
    [46.9231,79.8718],[48.2051,84.1026],[50.0000,85.2564],[53.0769,85.2564],
    [55.3846,86.0256],[56.6667,86.0256],[56.1538,82.9487],[53.8462,80.6410],
    [51.2821,78.7180],[50.0000,78.7180],[47.9487,77.5641],[29.7436,59.8718],
    [29.7436,62.1795],[31.2821,62.5641],[57.9487,99.4872],[61.7949,99.1026],
    [64.8718,97.5641],[68.4615,94.1026],[70.7692,91.0256],[72.0513,86.4103],
    [73.8462,83.3333],[75.1282,79.1026],[76.6667,75.2564],[77.6923,71.4103],
    [79.7436,66.7949],[81.7949,60.2564],[83.3333,55.2564],[85.1282,51.4103],
    [86.4103,47.5641],[87.9487,46.0256],[89.4872,42.5641],[93.3333,39.8718],
    [95.3846,36.7949],[98.2051,33.7180],[56.6667,40.6410],[59.2308,38.3333],
    [60.7692,33.7180],[63.0769,29.1026],[64.1026,25.2564],[64.3590,24.1026],
    [74.3590,22.9487],[71.2821,22.9487],[67.9487,22.1795],[65.8974,20.2564],
    [63.0769,19.1026],[61.2821,19.1026],[58.7179,18.3333],[55.1282,18.3333],
    [52.3077,18.3333],[49.7436,17.5641],[47.4359,16.0256],[44.8718,13.7180],
    [48.7179,14.8718],[51.2821,14.8718],[54.1026,14.8718],[56.1538,14.1026],
    [52.0513,12.5641],[48.7179,11.0256],[47.1795,9.8718],[46.1538,6.0256],
    [50.5128,9.4872],[53.8462,10.2564],[57.4359,10.2564],[60.0000,10.6410],
    [64.1026,10.6410],[66.9231,10.6410],[71.2821,10.6410],[74.3590,10.6410],
    [78.2051,10.6410],[67.9487,8.7180],[68.4615,5.2564],[68.2051,2.9487],
    [37.6923,25.7692],[39.4872,25.3846],[91.2821,41.5385],[50.0000,95.7692],
    [47.9487,95.0000],[44.1026,92.6923],
], dtype=np.float32)
_DINOSAUR = torch.from_numpy(_DINOSAUR)
_DINOSAUR = _DINOSAUR - _DINOSAUR.mean(0)
_DINOSAUR = _DINOSAUR / _DINOSAUR.abs().max() * 2.0


def dinosaur(n: int) -> torch.Tensor:
    points = _DINOSAUR[torch.randint(_DINOSAUR.shape[0], (n,))].clone()
    return points + 0.02 * torch.randn_like(points)


def swiss_roll(n: int) -> torch.Tensor:
    t = 0.5 * math.pi + 4.0 * math.pi * torch.rand(n)
    return _normalize(torch.stack([t * torch.cos(t), t * torch.sin(t)], 1), 0.03)


def checkerboard(n: int) -> torch.Tensor:
    cells = [(i, j) for i in range(4) for j in range(4) if (i + j) % 2 == 0]
    per_cell = n // len(cells) + 1
    points = [
        torch.stack([torch.rand(per_cell) + i, torch.rand(per_cell) + j], 1)
        for i, j in cells
    ]
    return _normalize(torch.cat(points)[:n])


def two_moons(n: int) -> torch.Tensor:
    n_upper = n // 2
    upper_t = torch.rand(n_upper) * math.pi
    lower_t = torch.rand(n - n_upper) * math.pi
    upper = torch.stack([torch.cos(upper_t), torch.sin(upper_t)], 1)
    lower = torch.stack([1 - torch.cos(lower_t), 0.5 - torch.sin(lower_t)], 1)
    return _normalize(torch.cat([upper, lower]), 0.05)


def parallel_lines(n: int) -> torch.Tensor:
    line_count = 11
    per_line = n // line_count + 1
    points = [
        torch.stack([4 * torch.rand(per_line) - 2, y.expand(per_line)], 1)
        for y in torch.linspace(-2, 2, line_count)
    ]
    return _normalize(torch.cat(points)[:n], 0.02)


def tree(n: int) -> torch.Tensor:
    branch_count = 8
    trunk_count = n // (branch_count + 1)
    per_branch = (n - trunk_count) // branch_count + 1
    points = [torch.stack([torch.zeros(trunk_count), -2 + 2 * torch.rand(trunk_count)], 1)]
    for index in range(branch_count):
        angle = math.pi * (index + 0.5) / branch_count
        radius = 2 * torch.rand(per_branch)
        points.append(torch.stack([radius * math.cos(angle), radius * math.sin(angle)], 1))
    return _normalize(torch.cat(points)[:n], 0.03)


def star(n: int) -> torch.Tensor:
    vertices = []
    for index in range(5):
        outer = math.pi / 2 + 2 * math.pi * index / 5
        inner = outer + math.pi / 5
        vertices.extend([(2 * math.cos(outer), 2 * math.sin(outer)),
                         (0.8 * math.cos(inner), 0.8 * math.sin(inner))])
    per_edge = n // 10 + 1
    points = []
    for start, end in zip(vertices, vertices[1:] + vertices[:1]):
        weight = torch.rand(per_edge)
        x = start[0] + weight * (end[0] - start[0])
        y = start[1] + weight * (end[1] - start[1])
        points.append(torch.stack([x, y], 1))
    return _normalize(torch.cat(points)[:n], 0.03)


DATASETS: dict[str, Callable[[int], torch.Tensor]] = {
    "dinosaur": dinosaur,
    "swiss_roll": swiss_roll,
    "checkerboard": checkerboard,
    "two_moons": two_moons,
    "parallel_lines": parallel_lines,
    "tree": tree,
    "star": star,
}


def sample_dataset(name: str, count: int, device: torch.device) -> torch.Tensor:
    """Sample one of the seven paper datasets directly onto ``device``."""
    return DATASETS[name](count).to(device)
