import numpy as np
import pytest

from satellitic.analysis.protection import (
    ProtectionConfigurationError, resolve_acm_diagnostic,
    evaluate_acm_is_diagnostic,
)


def test_acm_diagnostic_is_absent_unless_explicitly_enabled():
    receiver = {"acm_modes": [{"modulation": "256-QAM", "coding_rate": "3/4", "required_cn_db": 25.0}]}
    assert resolve_acm_diagnostic({}, [receiver]) is None
    assert resolve_acm_diagnostic({"diagnostics": {"acm_is": {"enabled": False}}}, [receiver]) is None


def test_acm_mode_is_user_selected_and_must_be_supported():
    receiver = {"acm_modes": [{"modulation": "256-QAM", "coding_rate": "3/4", "required_cn_db": 25.0}]}
    cfg = {"diagnostics": {"acm_is": {"enabled": True, "modulation": "256-QAM", "coding_rate": "3/4"}}}
    assert resolve_acm_diagnostic(cfg, [receiver])["required_cn_db"] == 25.0
    bad = {"diagnostics": {"acm_is": {"enabled": True, "modulation": "1024-QAM", "coding_rate": "5/6"}}}
    with pytest.raises(ProtectionConfigurationError, match="does not declare"):
        resolve_acm_diagnostic(bad, [receiver])


def test_acm_diagnostic_requires_explicit_mode_and_threshold():
    with pytest.raises(ProtectionConfigurationError, match="requires modulation"):
        resolve_acm_diagnostic({"diagnostics": {"acm_is": {"enabled": True}}}, [{}])
    cfg = {"diagnostics": {"acm_is": {"enabled": True, "modulation": "256-QAM", "coding_rate": "3/4"}}}
    with pytest.raises(ProtectionConfigurationError, match="acm_modes"):
        resolve_acm_diagnostic(cfg, [{}])


def test_acm_interference_reduces_cn_and_margin_consistently():
    result = evaluate_acm_is_diagnostic(
        interference_dbw=np.array([-100.0, -90.0]),
        wanted_dbw=np.array([-70.0, -70.0]),
        noise_dbw=np.array([-100.0, -100.0]),
        required_cn_db=25.0,
    )
    assert np.allclose(result["is_db"], [-30.0, -20.0])
    assert result["cn_after_db"][1] < result["cn_after_db"][0]
    assert result["margin_after_db"][1] < result["margin_after_db"][0]
    assert np.all(result["margin_consumed_db"] >= 0)
