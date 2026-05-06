"""End-to-end smoke test for the PA outcome pipeline.

Verifies that the shipped V3 model artefacts load and that the pipeline
exposes the expected attributes.  Intentionally does NOT exercise full
prediction (requires a real PA feature row) — that lives in batch_backtest's
weekly OOS run.
"""
import pytest

from pa_outcome_pipeline import PAOutcomePipeline


@pytest.fixture(scope="module")
def pipeline():
    # Loading the booster + calibrators + embeddings is slow-ish; cache once
    # per module.
    return PAOutcomePipeline()


class TestPAPipelineLoad:
    def test_v3_full_model_loaded(self, pipeline):
        assert getattr(pipeline, "_use_v3", False) is True

    def test_feature_names_match_full_variant(self, pipeline):
        # The shipped "full" V3 build is the 174/176-feature variant
        # (60 base + permutation-importance expansion).  Anything materially
        # smaller means we accidentally fell back to a different build.
        n_features = len(pipeline._ml_feature_names)
        assert n_features >= 150, (
            f"Loaded only {n_features} features; expected the V3 full build "
            f"(~174–176)."
        )

    def test_calibrators_present_for_each_class(self, pipeline):
        # 7 PA outcome classes => 7 isotonic calibrators.
        assert len(pipeline._ml_calibrators) == 7
