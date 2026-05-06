"""Tests for the empirical umpire database loader.

The DB is built by build_umpire_db.py from Statcast called-strike rates with
empirical-Bayes shrinkage toward the league mean.  These tests verify the
shipped artefact loads cleanly and that its values fall in defensible ranges.
"""
import json
from pathlib import Path

import pytest

from game_environment import (
    UMPIRE_TENDENCIES,
    UMPIRE_DB_META,
    _ump_payload,
)


REFERENCE_DIR = Path(__file__).resolve().parent.parent / "data" / "reference"
UMP_DB_PATH = REFERENCE_DIR / "umpire_database.json"


@pytest.fixture(scope="module")
def raw_db():
    with open(UMP_DB_PATH) as f:
        return json.load(f)


class TestUmpireDatabaseArtifact:
    def test_db_file_ships_with_repo(self):
        assert UMP_DB_PATH.exists(), (
            f"Expected umpire DB at {UMP_DB_PATH}.  This file ships with the "
            "repo and is required for inference."
        )

    def test_loader_populated_in_memory_table(self):
        # We expect on the order of ~100 active HP umpires.
        assert len(UMPIRE_TENDENCIES) >= 50

    def test_meta_records_league_baseline(self):
        # Loader must expose the league CSR baseline used during shrinkage.
        assert "league_csr" in UMPIRE_DB_META
        league = float(UMPIRE_DB_META["league_csr"])
        # Called-strike rate on TAKEN pitches sits roughly in [0.28, 0.34].
        assert 0.25 <= league <= 0.40


class TestUmpireFactorsAreSensible:
    def test_factors_present_for_every_umpire(self):
        for name, t in UMPIRE_TENDENCIES.items():
            assert "k_factor" in t, f"missing k_factor for {name}"
            assert "bb_factor" in t, f"missing bb_factor for {name}"

    def test_factors_in_plausible_range(self):
        # Empirical-Bayes shrinkage with ~10 games of prior keeps individual
        # factors close to 1.0; even the most extreme umpire shouldn't blow
        # past ±10%.
        for name, t in UMPIRE_TENDENCIES.items():
            k, bb = t["k_factor"], t["bb_factor"]
            assert 0.85 <= k <= 1.15, f"{name} k_factor out of range: {k}"
            assert 0.85 <= bb <= 1.15, f"{name} bb_factor out of range: {bb}"

    def test_factors_average_near_one(self):
        # Empirical-Bayes shrinkage should keep the cross-umpire mean very
        # close to 1.0 by construction.
        ks = [t["k_factor"] for t in UMPIRE_TENDENCIES.values()]
        bbs = [t["bb_factor"] for t in UMPIRE_TENDENCIES.values()]
        assert abs(sum(ks) / len(ks) - 1.0) < 0.02
        assert abs(sum(bbs) / len(bbs) - 1.0) < 0.02

    def test_k_and_bb_factors_anti_correlate(self):
        # An umpire with a wide zone calls more strikes (k_factor > 1)
        # AND fewer walks (bb_factor < 1).  Expect strong negative correlation.
        ks = [t["k_factor"] for t in UMPIRE_TENDENCIES.values()]
        bbs = [t["bb_factor"] for t in UMPIRE_TENDENCIES.values()]
        n = len(ks)
        mk, mb = sum(ks) / n, sum(bbs) / n
        cov = sum((k - mk) * (b - mb) for k, b in zip(ks, bbs)) / n
        var_k = sum((k - mk) ** 2 for k in ks) / n
        var_b = sum((b - mb) ** 2 for b in bbs) / n
        corr = cov / ((var_k * var_b) ** 0.5)
        assert corr < -0.5, f"Expected anti-correlation, got r={corr:.3f}"


class TestUmpPayloadLookup:
    def test_known_umpire_returns_db_factors(self):
        # Pick any umpire actually in the DB.
        name = next(iter(UMPIRE_TENDENCIES))
        expected = UMPIRE_TENDENCIES[name]
        out = _ump_payload(name, uid=12345, source="test")
        assert out["umpire_name"] == name
        assert out["umpire_id"] == 12345
        assert out["umpire_source"] == "test"
        assert out["k_zone_factor"] == expected["k_factor"]
        assert out["bb_zone_factor"] == expected["bb_factor"]

    def test_unknown_umpire_falls_back_to_neutral(self):
        # Crew chiefs we've never seen must not crash inference; they get
        # the neutral 1.0/1.0 prior.
        out = _ump_payload("Definitely Not A Real Umpire", uid=0, source="test")
        assert out["k_zone_factor"] == 1.0
        assert out["bb_zone_factor"] == 1.0
