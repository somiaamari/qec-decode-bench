import math
import time
from dataclasses import dataclass

import numpy as np

from .circuits import memory_circuit
from .decoders import DECODERS


@dataclass(frozen=True)
class Result:
    decoder: str
    distance: int
    rounds: int
    p: float
    shots: int
    failures: int
    logical_error_per_shot: float
    logical_error_per_round: float
    ci_low: float
    ci_high: float
    decode_us_per_shot: float
    mean_defects: float


def per_round(per_shot: float, rounds: int) -> float:
    """Invert P = (1 - (1 - 2e)^rounds) / 2, the parity of independent flips per round."""
    if per_shot >= 0.5:
        return 0.5
    return (1 - (1 - 2 * per_shot) ** (1 / rounds)) / 2


def wilson_interval(failures: int, shots: int, z: float = 1.96) -> tuple[float, float]:
    rate = failures / shots
    denom = 1 + z**2 / shots
    centre = (rate + z**2 / (2 * shots)) / denom
    half = z * math.sqrt(rate * (1 - rate) / shots + z**2 / (4 * shots**2)) / denom
    low = 0.0 if failures == 0 else centre - half
    high = 1.0 if failures == shots else centre + half
    return low, high


def point_seed(seed: int, distance: int, p: float) -> int:
    # Keyed on the physical parameters so a point is unchanged if the sweep grid changes.
    state = np.random.SeedSequence([seed, distance, round(p * 1e9)]).generate_state(1, np.uint64)
    return int(state[0] >> 1)


def run_point(distance, p, shots, seed, rounds=None, noise="circuit", decoders=tuple(DECODERS)):
    """Sample one (distance, p) point and run every decoder on the same syndromes."""
    if shots < 1:
        raise ValueError("shots must be positive")
    rounds = distance if rounds is None else rounds
    circuit = memory_circuit(distance, p, rounds, noise)
    sampler = circuit.compile_detector_sampler(seed=point_seed(seed, distance, p))
    detections, observed = sampler.sample(shots, separate_observables=True)
    mean_defects = float(detections.sum(axis=1).mean())

    results = []
    for name in decoders:
        decoder = DECODERS[name](circuit)
        # Graph construction and first-call setup are kept out of the timing.
        decoder.decode_batch(detections[:1])
        start = time.perf_counter()
        predictions = decoder.decode_batch(detections)
        elapsed = time.perf_counter() - start

        failures = int(np.any(predictions != observed, axis=1).sum())
        low, high = wilson_interval(failures, shots)
        results.append(
            Result(
                decoder=name,
                distance=distance,
                rounds=rounds,
                p=p,
                shots=shots,
                failures=failures,
                logical_error_per_shot=failures / shots,
                logical_error_per_round=per_round(failures / shots, rounds),
                ci_low=per_round(low, rounds),
                ci_high=per_round(high, rounds),
                decode_us_per_shot=1e6 * elapsed / shots,
                mean_defects=mean_defects,
            )
        )
    return results


def run_sweep(distances, error_rates, shots, seed, rounds=None, noise="circuit", progress=None):
    results = []
    for distance in distances:
        for p in error_rates:
            point = run_point(distance, p, shots, seed, rounds, noise)
            results.extend(point)
            if progress:
                progress(point)
    return results
