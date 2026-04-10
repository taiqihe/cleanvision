"""Tests for error handling and None-hash deduplication correctness."""
import warnings
from io import BytesIO
from typing import Any, Dict, List, Optional, Union
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cleanvision.issue_managers import IssueType
from cleanvision.issue_managers.duplicate_issue_manager import DuplicateIssueManager
from cleanvision.issue_managers.image_property_issue_manager import (
    ImagePropertyIssueManager,
    compute_scores,
)

EXACT = IssueType.EXACT_DUPLICATES.value
NEAR = IssueType.NEAR_DUPLICATES.value
DARK = IssueType.DARK.value
BLURRY = IssueType.BLURRY.value


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_image(r=128, g=128, b=128, size=(10, 10)):
    arr = np.full((*size, 3), [r, g, b], dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


class FakeDataset:
    """Minimal dataset-like object for testing."""

    def __init__(self, images: Dict[Any, Optional[Image.Image]]):
        self._images = images
        self.index = list(images.keys())

    def __getitem__(self, item):
        img = self._images[item]
        if img is None:
            raise OSError(f"Simulated load failure for {item}")
        return img

    def __len__(self):
        return len(self._images)

    def get_name(self, item):
        return str(item)


# ---------------------------------------------------------------------------
# 1A/1B: FSDataset / TorchDataset __getitem__ — tested via compute_scores
# ---------------------------------------------------------------------------


class TestComputeScoresErrorHandling:
    def test_unloadable_image_returns_index_only(self):
        """compute_scores returns only {'index': idx} when image fails to load."""
        dataset = FakeDataset({0: None})
        image_properties = ImagePropertyIssueManager()._get_image_properties()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = compute_scores(0, dataset, [DARK], image_properties)

        assert result == {"index": 0}
        assert len(w) == 1
        assert "Could not load image" in str(w[0].message)

    def test_failing_property_leaves_others_intact(self):
        """If one property raises, others still succeed and that key is absent."""
        img = _make_image()
        dataset = FakeDataset({0: img})
        manager = ImagePropertyIssueManager()

        # Make the BLURRY property's calculate raise
        original_calculate = manager.image_properties[BLURRY].calculate
        manager.image_properties[BLURRY].calculate = MagicMock(
            side_effect=RuntimeError("boom")
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = compute_scores(
                0, dataset, [DARK, BLURRY], manager.image_properties
            )

        # DARK properties should be present; BLURRY properties absent
        assert "index" in result
        # brightness is computed by DARK property
        assert "brightness" in result
        # blurriness is NOT present since that property failed
        assert "blurriness" not in result
        # warning was emitted
        assert any("blurry" in str(ww.message).lower() for ww in w)

        manager.image_properties[BLURRY].calculate = original_calculate


# ---------------------------------------------------------------------------
# 1C: update_issues — guard when all images fail a property
# ---------------------------------------------------------------------------


class TestUpdateIssuesAllFail:
    def _run_find_issues(self, dataset, issue_types_params):
        manager = ImagePropertyIssueManager()
        manager.find_issues(
            params=issue_types_params,
            dataset=dataset,
            imagelab_info={"statistics": {}},
            n_jobs=1,
            verbose=False,
        )
        return manager

    def test_all_images_fail_no_keyerror(self):
        """When all images fail to load, find_issues should not raise and scores should be NaN."""
        # All images fail
        dataset = FakeDataset({0: None, 1: None, 2: None})
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            manager = self._run_find_issues(dataset, {DARK: {}})

        dark_score_col = f"{DARK}_score"
        assert dark_score_col in manager.issues.columns
        assert manager.issues[dark_score_col].isna().all()

    def test_some_images_fail_others_ok(self):
        """When some images fail and some load, NaN for failed and values for valid."""
        dataset = FakeDataset({0: None, 1: _make_image(), 2: _make_image(r=10)})
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            manager = self._run_find_issues(dataset, {DARK: {}})

        dark_score_col = f"{DARK}_score"
        assert manager.issues.loc[0, dark_score_col] is np.nan or pd.isna(
            manager.issues.loc[0, dark_score_col]
        )
        assert not pd.isna(manager.issues.loc[1, dark_score_col])
        assert not pd.isna(manager.issues.loc[2, dark_score_col])


# ---------------------------------------------------------------------------
# 1D: None hashes must NOT be grouped as duplicates
# ---------------------------------------------------------------------------


class TestNoneHashNotGroupedAsDuplicate:
    def _run_dup_find_issues(self, dataset, issue_types_params):
        manager = DuplicateIssueManager()
        manager.find_issues(
            params=issue_types_params,
            dataset=dataset,
            imagelab_info={"statistics": {}},
            n_jobs=1,
            verbose=False,
        )
        return manager

    def test_corrupt_images_not_flagged_as_duplicates(self):
        """Two unloadable images share None hash but must NOT be grouped as duplicates."""
        dataset = FakeDataset({0: None, 1: None, 2: _make_image()})
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            manager = self._run_dup_find_issues(dataset, {EXACT: {}})

        exact_score_col = f"{EXACT}_score"
        # images 0 and 1 failed to hash — they should have score 1.0 (not duplicates)
        assert manager.issues.loc[0, exact_score_col] == 1.0
        assert manager.issues.loc[1, exact_score_col] == 1.0

    def test_real_duplicates_still_detected(self):
        """Ensure genuine duplicates are still flagged after the None-hash fix."""
        img = _make_image(r=100, g=150, b=200)
        dataset = FakeDataset({0: img, 1: img.copy(), 2: _make_image(r=50)})
        manager = self._run_dup_find_issues(dataset, {EXACT: {}})

        exact_score_col = f"{EXACT}_score"
        # images 0 and 1 are duplicates (score < 1)
        assert manager.issues.loc[0, exact_score_col] < 1.0
        assert manager.issues.loc[1, exact_score_col] < 1.0
        # image 2 is unique
        assert manager.issues.loc[2, exact_score_col] == 1.0


# ---------------------------------------------------------------------------
# 1F: SizeProperty.get_scores — all-NaN guard
# ---------------------------------------------------------------------------


class TestSizePropertyAllNaN:
    def test_all_nan_returns_nan_scores(self):
        """SizeProperty.get_scores should return NaN scores (not crash) on all-NaN input."""
        from cleanvision.issue_managers.image_property import SizeProperty
        from cleanvision.utils.utils import get_score_colname

        prop = SizeProperty()
        raw = pd.DataFrame({"size": [np.nan, np.nan, np.nan]})
        scores = prop.get_scores(raw, IssueType.ODD_SIZE.value)
        score_col = get_score_colname(IssueType.ODD_SIZE.value)
        assert score_col in scores.columns
        assert scores[score_col].isna().all()
