from scripts.verify_results import verify


def test_results():
    assert verify() == {"assets": 18, "csvs": 13, "figures": 4}
