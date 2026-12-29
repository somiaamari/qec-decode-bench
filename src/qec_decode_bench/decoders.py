"""Both decoders work on the same weighted matching graph and take a
(shots, detectors) boolean array, returning (shots, observables) predictions.
"""

import numpy as np
import pymatching
import stim
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def matching_graph(circuit: stim.Circuit) -> pymatching.Matching:
    # Y errors and hook errors flip more than two detectors; decompose_errors
    # splits them into graphlike pieces, discarding the correlation between them.
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


class MwpmDecoder:
    name = "mwpm"

    def __init__(self, circuit: stim.Circuit):
        self._matching = matching_graph(circuit)

    def decode_batch(self, detections: np.ndarray) -> np.ndarray:
        return self._matching.decode_batch(detections).astype(bool)


class GreedyDecoder:
    """Takes matches in order of path weight per defect removed: the cheapest
    remaining defect pair or defect-boundary link, never revisiting a choice.
    """

    name = "greedy"

    def __init__(self, circuit: stim.Circuit):
        matching = matching_graph(circuit)
        num_detectors = circuit.num_detectors
        self._num_observables = circuit.num_observables
        if self._num_observables != 1:
            raise ValueError("GreedyDecoder supports exactly one logical observable")

        # All boundary edges end on one virtual node placed after the detectors.
        boundary = num_detectors
        weights, flips = {}, {}
        for u, v, attrs in matching.edges():
            v = boundary if v is None else v
            for a, b in ((u, v), (v, u)):
                weight = attrs["weight"]
                if (a, b) not in weights or weight < weights[a, b]:
                    weights[a, b] = weight
                    flips[a, b] = 0 in attrs["fault_ids"]

        rows, cols = zip(*weights)
        graph = csr_matrix((list(weights.values()), (rows, cols)), shape=(boundary + 1,) * 2)
        dist, pred = dijkstra(graph, return_predecessors=True)

        # parity[s, t]: whether the shortest s-t path crosses the logical observable.
        # Visiting targets by increasing distance guarantees the predecessor is done.
        parity = np.zeros(dist.shape, dtype=bool)
        for source in range(boundary + 1):
            for target in np.argsort(dist[source], kind="stable"):
                previous = pred[source, target]
                if previous >= 0:
                    parity[source, target] = parity[source, previous] ^ flips[previous, target]

        self._dist = dist[:num_detectors, :num_detectors]
        self._parity = parity[:num_detectors, :num_detectors]
        self._boundary_dist = dist[:num_detectors, boundary]
        self._boundary_parity = parity[:num_detectors, boundary]

    def decode_batch(self, detections: np.ndarray) -> np.ndarray:
        predictions = np.zeros((len(detections), self._num_observables), dtype=bool)
        for shot, syndrome in enumerate(detections):
            predictions[shot, 0] = self._decode(np.flatnonzero(syndrome))
        return predictions

    def _decode(self, defects: np.ndarray) -> bool:
        count = len(defects)
        if count == 0:
            return False

        i, j = np.triu_indices(count, k=1)
        pair_cost = self._dist[defects[i], defects[j]]
        pair_flip = self._parity[defects[i], defects[j]]

        # Index `count` in `second` stands for the boundary.
        first = np.concatenate([i, np.arange(count)])
        second = np.concatenate([j, np.full(count, count)])
        # A pair clears two defects and a boundary match only one, hence the factor 2.
        # Without it a single fault next to the boundary can be split into two
        # boundary matches with the wrong logical parity.
        cost = np.concatenate([pair_cost, 2 * self._boundary_dist[defects]])
        flip = np.concatenate([pair_flip, self._boundary_parity[defects]])
        order = np.argsort(cost, kind="stable")

        used = [False] * (count + 1)
        remaining = count
        result = False
        for a, b, f in zip(first[order].tolist(), second[order].tolist(), flip[order].tolist()):
            if used[a] or used[b]:
                continue
            used[a] = True
            remaining -= 1
            if b != count:
                used[b] = True
                remaining -= 1
            result ^= f
            if remaining == 0:
                break
        return result


DECODERS = {cls.name: cls for cls in (MwpmDecoder, GreedyDecoder)}
