"""Synthetic unit tests for agent.creative_tool.

All fixtures here are synthetic and strictly for unit testing—never real client evidence.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agent import creative_tool
from agent.creative_tool import (
    CREATIVE_SCHEMA,
    REQUIRED_CREATIVE_COLUMNS,
    CreativeComparisonResult,
    CreativeHistoryResult,
    CreativeInspectionResult,
    EvidenceUnavailable,
    compare_creative_versions,
    get_creative_history,
    inspect_creative,
    load_creative_data,
    validate_creative_data,
)


def _synthetic_creative_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "campaign_id": "synth_camp_1",
        "ad_id": "synth_ad_1",
        "creative_version_id": "v1",
        "creative_type": "image",
        "headline": "Synthetic Headline",
        "primary_text": "Synthetic primary copy.",
        "description": "Synthetic description.",
        "media_path": None,
        "change_description": "Initial synthetic version",
        "created_at": "2026-01-01T10:00:00Z",
    }
    row.update(overrides)
    return row


def test_schema_defined_and_tool_independent() -> None:
    for col in REQUIRED_CREATIVE_COLUMNS:
        assert col in CREATIVE_SCHEMA
    for mod in ("agent.brief_tool", "agent.performance_tool", "agent.data_loader"):
        assert mod not in creative_tool.__dict__


def test_missing_dataset_returns_evidence_unavailable(tmp_path: Path) -> None:
    assert isinstance(load_creative_data(), EvidenceUnavailable)

    missing_csv = tmp_path / "missing_creatives.csv"
    assert isinstance(load_creative_data(missing_csv), EvidenceUnavailable)
    assert isinstance(inspect_creative("synth_ad_1", file_path=missing_csv), EvidenceUnavailable)
    assert isinstance(
        compare_creative_versions("synth_ad_1", "v1", "v2", file_path=missing_csv),
        EvidenceUnavailable,
    )
    assert isinstance(
        get_creative_history("synth_ad_1", file_path=missing_csv),
        EvidenceUnavailable,
    )


def test_valid_creative_retrieval_and_history(tmp_path: Path) -> None:
    media_file = tmp_path / "banner.png"
    media_file.write_bytes(b"fake-png-bytes")

    csv_path = tmp_path / "creatives.csv"
    df = pd.DataFrame(
        [
            _synthetic_creative_row(
                creative_version_id="v2",
                headline="Updated Synthetic Headline",
                media_path="banner.png",
                change_description="Changed headline and added banner",
                created_at="2026-01-05T10:00:00Z",
            ),
            _synthetic_creative_row(
                creative_version_id="v1",
                created_at="2026-01-01T10:00:00Z",
            ),
        ]
    )
    df.to_csv(csv_path, index=False)

    loaded = load_creative_data(csv_path)
    assert not isinstance(loaded, EvidenceUnavailable)
    assert loaded.validation.is_valid is True

    # Specific version retrieval
    v1_res = inspect_creative("synth_ad_1", version_id="v1", file_path=csv_path)
    assert isinstance(v1_res, CreativeInspectionResult)
    assert v1_res.status == "ok"
    assert v1_res.selected_record is not None
    assert v1_res.selected_record.creative_version_id == "v1"
    assert v1_res.selected_record.media_status == "not_provided"
    assert v1_res.selected_record.media_exists is None

    # Default (no version_id) selects latest chronological version
    latest_res = inspect_creative("synth_ad_1", file_path=csv_path)
    assert isinstance(latest_res, CreativeInspectionResult)
    assert latest_res.selected_record is not None
    assert latest_res.selected_record.creative_version_id == "v2"
    assert latest_res.selected_record.media_status == "available"
    assert latest_res.selected_record.media_exists is True

    # Chronological history
    history = get_creative_history("synth_ad_1", file_path=csv_path)
    assert isinstance(history, CreativeHistoryResult)
    assert history.status == "ok"
    assert history.total_versions == 2
    assert [v.creative_version_id for v in history.versions] == ["v1", "v2"]
    assert history.performance_impact_proven is False


def test_version_comparison_separates_observed_changes_from_performance_impact() -> None:
    df = pd.DataFrame(
        [
            _synthetic_creative_row(
                creative_version_id="v1",
                headline="Old Headline",
                primary_text="Original copy",
            ),
            _synthetic_creative_row(
                creative_version_id="v2",
                headline="New Headline",
                primary_text="Original copy",
                change_description="Claims +30% CTR in metadata note",
                created_at="2026-01-02T10:00:00Z",
            ),
        ]
    )

    cmp_res = compare_creative_versions("synth_ad_1", "v1", "v2", data=df)
    assert isinstance(cmp_res, CreativeComparisonResult)
    assert cmp_res.status == "ok"
    assert list(cmp_res.field_diffs.keys()) == ["headline"]
    assert cmp_res.field_diffs["headline"].version_a_value == "Old Headline"
    assert cmp_res.field_diffs["headline"].version_b_value == "New Headline"
    assert len(cmp_res.observed_changes) == 1
    assert cmp_res.performance_impact_proven is False
    assert "does not establish" in cmp_res.performance_evidence_note


def test_missing_media_handled_gracefully(tmp_path: Path) -> None:
    csv_path = tmp_path / "creatives_missing_media.csv"
    df = pd.DataFrame(
        [_synthetic_creative_row(media_path="assets/missing_video.mp4", creative_type="video")]
    )
    df.to_csv(csv_path, index=False)

    res = inspect_creative("synth_ad_1", file_path=csv_path)
    assert isinstance(res, CreativeInspectionResult)
    assert res.status == "ok"
    assert res.selected_record is not None
    assert res.selected_record.media_path == "assets/missing_video.mp4"
    assert res.selected_record.media_status == "missing_file"
    assert res.selected_record.media_exists is False


def test_unknown_ad_and_version_ids_handled_gracefully() -> None:
    df = pd.DataFrame([_synthetic_creative_row()])

    unknown_ad = inspect_creative("unknown_ad", data=df)
    assert isinstance(unknown_ad, CreativeInspectionResult)
    assert unknown_ad.status == "not_found"
    assert unknown_ad.selected_record is None

    unknown_ver = inspect_creative("synth_ad_1", version_id="v99", data=df)
    assert isinstance(unknown_ver, CreativeInspectionResult)
    assert unknown_ver.status == "not_found"

    unknown_cmp = compare_creative_versions("synth_ad_1", "v1", "v99", data=df)
    assert isinstance(unknown_cmp, CreativeComparisonResult)
    assert unknown_cmp.status == "not_found"

    unknown_hist = get_creative_history("unknown_ad", data=df)
    assert isinstance(unknown_hist, CreativeHistoryResult)
    assert unknown_hist.status == "not_found"
    assert unknown_hist.total_versions == 0


def test_incomplete_creative_metadata_preserved_without_invention() -> None:
    df = pd.DataFrame(
        [
            _synthetic_creative_row(
                creative_version_id="v1",
                headline=None,
                description=None,
                change_description=None,
            ),
            _synthetic_creative_row(
                creative_version_id="v2",
                headline="Filled Headline",
                created_at="2026-01-02T10:00:00Z",
            ),
        ]
    )

    res = inspect_creative("synth_ad_1", version_id="v1", data=df)
    assert isinstance(res, CreativeInspectionResult)
    assert res.selected_record is not None
    assert res.selected_record.headline is None
    assert res.selected_record.description is None
    assert res.selected_record.change_description is None
    assert res.selected_record.is_metadata_complete is False
    assert set(res.selected_record.missing_fields) == {
        "headline",
        "description",
        "change_description",
    }

    cmp_res = compare_creative_versions("synth_ad_1", "v1", "v2", data=df)
    assert isinstance(cmp_res, CreativeComparisonResult)
    assert cmp_res.status == "ok"
    assert len(cmp_res.incomplete_metadata_warnings) == 1
    assert cmp_res.performance_impact_proven is False


def test_invalid_creative_schema_rejected() -> None:
    # Missing columns & extra column
    bad_df = pd.DataFrame([{"ad_id": "a1", "unexpected": "x"}])
    val = validate_creative_data(bad_df)
    assert val.is_valid is False
    assert "campaign_id" in val.missing_columns
    assert val.extra_columns == ["unexpected"]

    with pytest.raises(ValueError, match="Invalid creative dataset"):
        inspect_creative("a1", data=bad_df)

    # Invalid creative_type
    bad_type_df = pd.DataFrame([_synthetic_creative_row(creative_type="audio_only")])
    bad_type_val = validate_creative_data(bad_type_df)
    assert bad_type_val.is_valid is False
    assert any("Invalid creative_type" in err for err in bad_type_val.errors)

    # Empty DataFrame
    empty_df = pd.DataFrame(columns=list(REQUIRED_CREATIVE_COLUMNS))
    assert validate_creative_data(empty_df).is_valid is False
