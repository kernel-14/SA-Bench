import unittest
from pathlib import Path

from sa_bench.aggregator import aggregate_result
from sa_bench.types import Dimension, SAUScoreResult, ScoredClaim


def score(dimensions):
    claims = {}
    for dim, scores in dimensions.items():
        claims[dim] = [
            ScoredClaim(
                id=f"{dim.value}-{index}", claim="test", source="", score=value,
                search_rounds=0, judge_reasoning="test",
            )
            for index, value in enumerate(scores)
        ]
    return aggregate_result(paper_id="example", repo_path=Path("."), model="offline", scored_claims=claims)


class TestScoreAggregation(unittest.TestCase):
    def test_unequal_dimension_sizes(self):
        result = score({Dimension.D1: [1.0], Dimension.D2: [0.0, 0.0, 0.0], Dimension.D3: []})
        self.assertEqual(result.overall_score, 0.5)
        self.assertEqual(result.claim_micro_score, 0.25)
        self.assertEqual(result.model_dump()["claim_micro_score"], 0.25)

    def test_round_once_from_raw_claims(self):
        result = score({Dimension.D1: [0.25, 0], Dimension.D2: [0.5, 0, 0, 0, 0, 0]})
        self.assertEqual(result.claim_micro_score, 0.0938)

    def test_single_dimension_and_empty_result(self):
        result = score({Dimension.D3: [0.25, 0.75]})
        self.assertEqual(result.overall_score, result.claim_micro_score)
        self.assertIsNone(score({}).claim_micro_score)

    def test_old_score_files_can_still_be_loaded(self):
        payload = score({Dimension.D1: [1]}).model_dump()
        del payload["claim_micro_score"]
        legacy = SAUScoreResult.model_validate(payload)
        self.assertEqual(legacy.overall_score, 1)
        self.assertIsNone(legacy.claim_micro_score)
