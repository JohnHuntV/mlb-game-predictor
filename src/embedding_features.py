"""
Embedding Loader — shared by training and inference
====================================================

Loads pre-trained batter/pitcher embeddings and provides them as
additional features for the LightGBM model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# Embedding artefacts live in data/reference/ at the repo root
# (sibling of src/).  Fall back to the script directory for legacy layouts.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_REFERENCE_DIR = _REPO_ROOT / 'data' / 'reference'
DATA_DIR = _REFERENCE_DIR if _REFERENCE_DIR.exists() else Path(__file__).parent

# Feature name prefixes
_BAT_PREFIX = 'emb_bat_'
_PIT_PREFIX = 'emb_pit_'


class EmbeddingProvider:
    """Loads and serves player embeddings as feature dicts."""

    def __init__(self):
        self.batter_emb: Optional[np.ndarray] = None
        self.pitcher_emb: Optional[np.ndarray] = None
        self.batter_id_map: Dict[str, int] = {}
        self.pitcher_id_map: Dict[str, int] = {}
        self.batter_dim = 0
        self.pitcher_dim = 0
        self._loaded = False

        # Mean embeddings for unseen players (cold start)
        self._batter_mean: Optional[np.ndarray] = None
        self._pitcher_mean: Optional[np.ndarray] = None

    def load(self, emb_path: Optional[Path] = None,
             map_path: Optional[Path] = None) -> bool:
        """Load embeddings from disk. Returns True if successful."""
        emb_path = emb_path or (DATA_DIR / 'player_embeddings.npz')
        map_path = map_path or (DATA_DIR / 'embedding_id_maps.json')

        if not emb_path.exists() or not map_path.exists():
            log.info("No embedding files found — embeddings disabled")
            return False

        try:
            data = np.load(emb_path)
            self.batter_emb = data['batter_embeddings']
            self.pitcher_emb = data['pitcher_embeddings']

            with open(map_path) as f:
                maps = json.load(f)
            self.batter_id_map = maps['batter_id_map']
            self.pitcher_id_map = maps['pitcher_id_map']
            self.batter_dim = maps.get('batter_emb_dim', self.batter_emb.shape[1])
            self.pitcher_dim = maps.get('pitcher_emb_dim', self.pitcher_emb.shape[1])

            # Precompute means for cold start
            self._batter_mean = self.batter_emb.mean(axis=0)
            self._pitcher_mean = self.pitcher_emb.mean(axis=0)

            self._loaded = True
            log.info(f"Loaded embeddings: {self.batter_emb.shape[0]} batters "
                     f"({self.batter_dim}d), {self.pitcher_emb.shape[0]} pitchers "
                     f"({self.pitcher_dim}d)")
            return True

        except Exception as e:
            log.warning(f"Failed to load embeddings: {e}")
            self._loaded = False
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def get_batter_features(self, batter_id: str) -> dict:
        """Return embedding features for a batter as a named dict."""
        if not self._loaded:
            return {}

        idx = self.batter_id_map.get(batter_id)
        if idx is not None:
            vec = self.batter_emb[idx]
        else:
            vec = self._batter_mean

        return {f'{_BAT_PREFIX}{i}': float(vec[i]) for i in range(self.batter_dim)}

    def get_pitcher_features(self, pitcher_id: str) -> dict:
        """Return embedding features for a pitcher as a named dict."""
        if not self._loaded:
            return {}

        idx = self.pitcher_id_map.get(pitcher_id)
        if idx is not None:
            vec = self.pitcher_emb[idx]
        else:
            vec = self._pitcher_mean

        return {f'{_PIT_PREFIX}{i}': float(vec[i]) for i in range(self.pitcher_dim)}

    def feature_names(self) -> list:
        """Return the ordered list of embedding feature names."""
        if not self._loaded:
            return []
        bat_names = [f'{_BAT_PREFIX}{i}' for i in range(self.batter_dim)]
        pit_names = [f'{_PIT_PREFIX}{i}' for i in range(self.pitcher_dim)]
        return bat_names + pit_names

    def total_dim(self) -> int:
        """Total number of embedding features added."""
        if not self._loaded:
            return 0
        return self.batter_dim + self.pitcher_dim


# Module-level singleton
_provider: Optional[EmbeddingProvider] = None


def get_embedding_provider() -> EmbeddingProvider:
    """Get or create the global embedding provider (lazy-loaded)."""
    global _provider
    if _provider is None:
        _provider = EmbeddingProvider()
        _provider.load()
    return _provider
