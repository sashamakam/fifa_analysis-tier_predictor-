import unittest

from fastapi import HTTPException

from backend import TeamSeason, predict


class TierTests(unittest.TestCase):
    def setUp(self):
        self.season = TeamSeason(
            squad_avg_rating=68, squad_min_rating=58, squad_rating_std=4,
            rating_range=16, buildUpPlayPassing=50, defencePressure=50,
            chanceCreationShooting=50, played=38, wins=15, losses=15, draws=8,
        )

    def test_probabilities_match_label(self):
        result = predict(self.season)
        scores = result["probabilities"]
        self.assertEqual(set(scores), {"Top", "Mid", "Bottom"})
        self.assertAlmostEqual(sum(scores.values()), 1, places=3)
        self.assertEqual(max(scores, key=scores.get), result["predicted_tier"])

    def test_inconsistent_record(self):
        self.season.draws += 1
        with self.assertRaises(HTTPException):
            predict(self.season)
