import numpy as np
import pytest

from satellitic.analysis.study import PropagationAdapter, PropagationProfile, StudyPlanError


@pytest.mark.pyitu
def test_pyitu_result_contract_is_accepted_structurally():
    pyitu = pytest.importorskip('pyitu')
    from pyitu import ExceedanceCurve, PropagationResult

    profile = PropagationProfile(id='rain', model='itu-r-p.618-14', mode='statistical')
    curve = ExceedanceCurve([0.01, 0.1, 1.0], [25.0, 15.0, 5.0])
    expected = PropagationResult(model='itu-r-p.618-14', mode='statistical', edition='14',
        exceedance_curves={'total': curve}, provenance={'recommendation': 'P.618-14'})
    adapter = PropagationAdapter(profile, lambda **kwargs: expected)
    actual = adapter(frequency_hz=20e9)
    assert actual.mode == 'statistical'
    assert actual.attenuation_db is None
    assert actual.exceedance_curves['total'].attenuation_db.tolist() == [25.0, 15.0, 5.0]
    assert actual.provenance['recommendation'] == 'P.618-14'


def test_result_model_mismatch_rejected():
    from satellitic.analysis.study import PropagationOutput
    profile = PropagationProfile(id='gas', model='itu-r-p.676-13-annex-1')
    adapter = PropagationAdapter(profile, lambda **kwargs: PropagationOutput(
        attenuation_db=np.array([1.0]), model='wrong-model', mode='deterministic'))
    with pytest.raises(StudyPlanError):
        adapter(frequency_hz=20e9)
