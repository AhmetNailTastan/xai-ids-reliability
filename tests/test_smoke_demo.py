from scripts.smoke_demo import run_demo


def test_synthetic_smoke_demo():
    result = run_demo()
    assert result["rows"] == 120
    assert result["features"] == 6
