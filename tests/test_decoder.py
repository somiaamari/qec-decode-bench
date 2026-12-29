import json
from types import SimpleNamespace

import numpy as np
import pytest

from qec_decode_bench.benchmark import per_round, run_point, wilson_interval
from qec_decode_bench.circuits import memory_circuit
from qec_decode_bench.cli import main
from qec_decode_bench.decoders import DECODERS, GreedyDecoder, matching_graph

SEED = 7


def by_decoder(results):
    return {r.decoder: r for r in results}


@pytest.mark.parametrize("distance", [3, 5])
def test_detector_count_and_prediction_shape(distance):
    circuit = memory_circuit(distance, 0.005)
    assert circuit.num_detectors == (distance**2 - 1) * distance
    detections, observed = circuit.compile_detector_sampler(seed=SEED).sample(
        50, separate_observables=True
    )
    for cls in DECODERS.values():
        assert cls(circuit).decode_batch(detections).shape == observed.shape == (50, 1)


@pytest.mark.parametrize("name", DECODERS)
def test_noiseless_circuit_never_fails(name):
    circuit = memory_circuit(3, 0.0)
    detections, observed = circuit.compile_detector_sampler(seed=SEED).sample(
        100, separate_observables=True
    )
    assert not detections.any() and not observed.any()
    # A noiseless circuit has an empty error model, so decode against a noisy graph.
    decoder = DECODERS[name](memory_circuit(3, 0.001))
    assert not decoder.decode_batch(detections).any()


@pytest.mark.parametrize("name", DECODERS)
@pytest.mark.parametrize("distance", [3, 5])
def test_single_graph_edge_is_corrected(name, distance):
    circuit = memory_circuit(distance, 0.001)
    edges = matching_graph(circuit).edges()
    syndromes = np.zeros((len(edges), circuit.num_detectors), dtype=bool)
    expected = np.zeros((len(edges), 1), dtype=bool)
    for row, (u, v, attrs) in enumerate(edges):
        syndromes[row, u] = True
        if v is not None:
            syndromes[row, v] = True
        expected[row, 0] = 0 in attrs["fault_ids"]
    np.testing.assert_array_equal(DECODERS[name](circuit).decode_batch(syndromes), expected)


def test_same_seed_gives_same_failures():
    first = run_point(3, 0.008, 2000, SEED)
    second = run_point(3, 0.008, 2000, SEED)
    assert [r.failures for r in first] == [r.failures for r in second]


@pytest.mark.parametrize("name", DECODERS)
def test_error_rate_grows_with_physical_noise(name):
    low = by_decoder(run_point(3, 0.002, 5000, SEED))[name]
    high = by_decoder(run_point(3, 0.01, 5000, SEED))[name]
    assert 0 <= low.ci_low <= low.logical_error_per_round <= low.ci_high
    assert low.ci_high < high.ci_low
    assert high.logical_error_per_round <= 0.5


def test_matching_improves_with_distance_below_threshold():
    d3 = by_decoder(run_point(3, 0.002, 20_000, SEED, decoders=["mwpm"]))["mwpm"]
    d5 = by_decoder(run_point(5, 0.002, 20_000, SEED, decoders=["mwpm"]))["mwpm"]
    assert d5.ci_high < d3.ci_low


def test_matching_beats_greedy_on_shared_samples():
    results = by_decoder(run_point(5, 0.006, 5000, SEED))
    assert results["mwpm"].failures < results["greedy"].failures


def test_greedy_keeps_lowest_weight_parallel_edge(monkeypatch):
    parallel_edges = [
        (0, 1, {"weight": 1.0, "fault_ids": set()}),
        (0, 1, {"weight": 5.0, "fault_ids": {0}}),
    ]
    monkeypatch.setattr(
        "qec_decode_bench.decoders.matching_graph",
        lambda _: SimpleNamespace(edges=lambda: parallel_edges),
    )
    decoder = GreedyDecoder(SimpleNamespace(num_detectors=2, num_observables=1))
    detections = np.array([[True, True]])

    np.testing.assert_array_equal(decoder.decode_batch(detections), [[False]])


@pytest.mark.parametrize("rounds", [1, 5, 25])
def test_per_round_inverts_parity_accumulation(rounds):
    epsilon = 0.01
    per_shot = (1 - (1 - 2 * epsilon) ** rounds) / 2
    assert per_round(per_shot, rounds) == pytest.approx(epsilon)


def test_wilson_interval_with_no_failures():
    low, high = wilson_interval(0, 1000)
    assert low == 0.0
    assert 0 < high < 0.01


@pytest.mark.parametrize("distance", [2, 4])
def test_even_distance_rejected(distance):
    with pytest.raises(ValueError):
        memory_circuit(distance, 0.001)


def test_cli_writes_artifacts(tmp_path):
    main(["run", "--distances", "3", "--error-rates", "0.005", "--shots", "200",
          "--noise", "phenomenological", "--out", str(tmp_path)])
    payload = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert len(payload["results"]) == len(DECODERS)
    for name in ("results.md", "logical_error.png", "decode_time.png"):
        assert (tmp_path / name).stat().st_size > 0


def fault_table(circuit):
    """Detector and observable signature of every error mechanism in the circuit."""
    syndromes, flips = [], []
    for instruction in circuit.detector_error_model().flattened():
        if instruction.type != "error":
            continue
        syndrome = np.zeros(circuit.num_detectors, dtype=bool)
        flip = False
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                syndrome[target.val] ^= True
            elif target.is_logical_observable_id():
                flip ^= True
        syndromes.append(syndrome)
        flips.append(flip)
    return np.array(syndromes), np.array(flips)


@pytest.mark.parametrize("name", DECODERS)
@pytest.mark.parametrize("distance", [3, 5])
def test_every_single_fault_is_corrected(name, distance):
    circuit = memory_circuit(distance, 0.001)
    syndromes, flips = fault_table(circuit)
    np.testing.assert_array_equal(DECODERS[name](circuit).decode_batch(syndromes)[:, 0], flips)


def test_greedy_loses_distance_on_fault_pairs():
    circuit = memory_circuit(5, 0.001)
    syndromes, flips = fault_table(circuit)
    a, b = np.random.default_rng(SEED).integers(len(flips), size=(2, 20_000))
    a, b = a[a != b], b[a != b]
    pairs, expected = syndromes[a] ^ syndromes[b], flips[a] ^ flips[b]
    wrong = {
        name: int((cls(circuit).decode_batch(pairs)[:, 0] != expected).sum())
        for name, cls in DECODERS.items()
    }
    assert wrong["mwpm"] == 0
    assert wrong["greedy"] > 0
