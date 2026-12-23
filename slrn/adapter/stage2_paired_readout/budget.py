"""One deadline for the L fits, evaluation and evidence."""

from ..bench import require


def estimate(values):
    return max(values[0], sum(values) / len(values)) if values else 0.0


def primary(phase, times, remaining):
    if phase == "train":
        reserve = (16 - len(times)) * estimate(times) + 60 + 272 + 60
    elif phase == "fit":
        reserve = 15 * (4 - len(times)) + 272 + 60
    else:
        require(phase == "dev", "unknown phase")
        reserve = 1.25 * ((32 - len(times)) * estimate(times) + 45)
    return {
        "phase": phase,
        "completed": len(times),
        "remaining_s": remaining,
        "reserve_s": reserve,
        "admitted": remaining >= reserve,
    }
