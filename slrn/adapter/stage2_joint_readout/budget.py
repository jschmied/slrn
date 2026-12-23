"""One deadline. Only elapsed time can admit the optional pair."""

from ..bench import require


def estimate(values):
    return max(values[0], sum(values) / len(values)) if values else 0.0


def primary(phase, times, remaining):
    if phase == "train":
        reserve = (16 - len(times)) * estimate(times) + 45 + 272 + 60
    elif phase == "fit":
        reserve = 15 * (3 - len(times)) + 272 + 60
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


def secondary(reader, done, batches, remaining):
    require(len(reader) == 32 and 0 <= done <= 6 and len(batches) <= 32, "optional counts")
    b = max(3.5, 2 * estimate(reader), estimate(batches))
    reserve = 1.25 * ((6 - done) * 15 + (32 - len(batches)) * b + 45) + 10
    return {
        "fits": done,
        "batches": len(batches),
        "batch_s": b,
        "reserve_s": reserve,
        "remaining_s": remaining,
        "admitted": remaining >= reserve,
    }
