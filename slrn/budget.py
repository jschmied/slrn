"""Fixed v0.11 budgets per configuration, counted in complete updates."""

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

SEQUENCE_LENGTH = 512
BATCH_SEQUENCES = 8
BATCH_POSITIONS = BATCH_SEQUENCES * SEQUENCE_LENGTH

SMOKE_UPDATES = 245
SCREENING_UPDATES = 977
ESCALATION_UPDATES = 2442
SMOKE_POSITIONS = SMOKE_UPDATES * BATCH_POSITIONS
SCREENING_POSITIONS = SCREENING_UPDATES * BATCH_POSITIONS
ESCALATION_POSITIONS = ESCALATION_UPDATES * BATCH_POSITIONS

# First complete update at or beyond 0.25M, 0.5M, 1M, 4M and 10M.
CHECKPOINT_UPDATES = (62, 123, SMOKE_UPDATES, SCREENING_UPDATES, ESCALATION_UPDATES)

WARMUP_UPDATES = 122
PEAK_LR = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0


def _scale(completed: int) -> float:
    # LambdaLR initializes at zero completed updates, ready for update one.
    return min(completed + 1, WARMUP_UPDATES) / WARMUP_UPDATES


def lr_for_update(update: int) -> float:
    """Learning rate used by the one-based optimizer update."""
    if type(update) is not int or not 1 <= update <= ESCALATION_UPDATES:
        raise ValueError("update must be an integer from 1 through 2442")
    return PEAK_LR * _scale(update - 1)


def make_scheduler(optimizer: Optimizer) -> LambdaLR:
    """Construct once with peak LR, then step after each full optimizer update."""
    if any(group.get("initial_lr", group["lr"]) != PEAK_LR for group in optimizer.param_groups):
        raise ValueError("initialize all optimizer groups with PEAK_LR")
    return LambdaLR(optimizer, _scale)
