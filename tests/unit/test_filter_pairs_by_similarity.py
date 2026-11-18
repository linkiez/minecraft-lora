import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from filter_pairs_by_similarity import keep_pair, parse_thresholds


def test_thresholds_are_read_per_category_with_a_default() -> None:
    thresholds = parse_thresholds(["block=0.55", "item=0.6"], default=0.5)

    assert thresholds("block") == 0.55 and thresholds("item") == 0.6 and thresholds("particle") == 0.5


def test_pairs_below_their_category_threshold_are_dropped() -> None:
    thresholds = parse_thresholds(["block=0.55"], default=0.6)

    assert keep_pair("block", 0.56, thresholds)
    assert not keep_pair("item", 0.58, thresholds)
