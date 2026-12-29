import stim

NOISE_MODELS = ("circuit", "phenomenological")


def memory_circuit(distance: int, p: float, rounds: int | None = None, noise: str = "circuit") -> stim.Circuit:
    """Rotated surface code Z-memory experiment, with rounds = distance by default."""
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"distance must be an odd integer >= 3, got {distance}")
    if not 0 <= p < 0.5:
        raise ValueError(f"p must be in [0, 0.5), got {p}")
    if noise not in NOISE_MODELS:
        raise ValueError(f"noise must be one of {NOISE_MODELS}, got {noise!r}")
    rounds = distance if rounds is None else rounds
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")

    # DEPOLARIZE1(p) applies X, Y, Z with p/3 each, so a data qubit flips a given
    # check type with probability 2p/3 per round.
    rates = {
        "before_round_data_depolarization": p,
        "before_measure_flip_probability": p,
    }
    if noise == "circuit":
        rates["after_clifford_depolarization"] = p
        rates["after_reset_flip_probability"] = p

    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=distance, rounds=rounds, **rates
    )
