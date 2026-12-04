import pytest
from backend.contracts import ProgressionInput



def test_mask_arithmetic_only():
    np = pytest.importorskip('numpy')
    from src.phytosim_v4.lesion_area import measure
    # Geometric unit fixture, never used for scientific scoring.
    options = dict(quality_ok=True, localized=True, reviewed=True, crop="test", disease="test")
    leaf = np.array([[1,1],[1,0]])
    mark = np.array([[1,0],[0,0]])
    out = measure(leaf, mark, **options)
    assert out["fraction"] == 1/3 and out["stage"] is None
    for flag in ("quality_ok","localized","reviewed"):
        assert measure(leaf,mark,**{**options,flag:False})["fraction"] is None
    for invalid in (None,1-leaf,mark*2,mark[:1]):
        assert measure(leaf,invalid,**options)["status"] == "withheld"


@pytest.mark.parametrize("state", [{},{"severity":-1},{"severity":0.3,"severity_reliable":False}])
def test_no_default_forecast(state):
    with pytest.raises(ValueError):
        ProgressionInput(initial_state=state,duration=7)

