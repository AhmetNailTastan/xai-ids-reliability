from scripts.verify_results import verify


def test_results():
    assert verify() == {"assets": 14, "csvs": 9, "figures": 4}
