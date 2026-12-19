"""Learn fitness-query weights from a run, favoring queries that vary across scenarios."""

import json
import math
import os
import statistics
from collections import defaultdict
from typing import Dict, List, Optional

from krkn_ai.utils.logger import get_logger

logger = get_logger(__name__)


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _discrimination(values: List[float]) -> float:
    """Relative spread of a query's values across scenarios; 0 when flat.
    Normalized by max magnitude (not mean)
    """
    finite = [float(v) for v in values if _is_finite_number(v)]
    if len(finite) < 2:
        return 0.0
    scale = max(abs(v) for v in finite)
    if scale == 0:
        return 0.0
    # Divide before pstdev so extreme finite magnitudes do not overflow variance.
    return statistics.pstdev(v / scale for v in finite)


def learn_weights(scenario_results, fitness_items) -> Dict[str, float]:
    """Normalized weight per query from per-scenario values; {} if there's no signal."""
    id_to_query = {item.id: item.query for item in fitness_items}
    by_query: Dict[str, List[float]] = defaultdict(list)
    for result in scenario_results:
        fitness = getattr(result, "fitness_result", None)
        if fitness is None:
            continue
        for score in fitness.scores:
            query = id_to_query.get(score.id)
            if query is not None:
                by_query[query].append(score.fitness_score)

    scores = {q: _discrimination(v) for q, v in by_query.items()}
    total = sum(scores.values())
    if not math.isfinite(total) or total <= 0:
        return {}
    return {q: round(s / total, 4) for q, s in scores.items()}


def save_learned_weights(weights: Dict[str, float], path: str) -> None:
    payload = json.dumps(weights, indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(payload)


def load_learned_weights(path: Optional[str]) -> Dict[str, float]:
    """Load learned weights; {} if the file is missing or not a JSON object."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            weights = json.load(f)
        if not isinstance(weights, dict):
            logger.warning("Learned weights %s must contain a JSON object", path)
            return {}
        valid: Dict[str, float] = {}
        for query, weight in weights.items():
            if (
                isinstance(query, str)
                and _is_finite_number(weight)
                and float(weight) >= 0.0
            ):
                valid[query] = float(weight)
            else:
                logger.warning(
                    "Ignoring invalid learned weight for %r in %s: %r",
                    query,
                    path,
                    weight,
                )
        return valid
    except (OSError, ValueError) as error:
        logger.warning("Could not read learned weights %s: %s", path, error)
        return {}
