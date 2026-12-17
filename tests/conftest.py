"""Keep small reference operations on one CPU thread."""

import torch

torch.set_num_threads(1)
