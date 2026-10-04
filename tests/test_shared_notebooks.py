import json
import re
from pathlib import Path


NOTEBOOK_ROOT = Path(__file__).resolve().parents[1] / "notebooks"


def test_shared_notebooks_are_output_free_and_path_clean():
    expected_cells = {"06": 14, "07": 29, "08": 48, "09": 263}
    for prefix, count in expected_cells.items():
        (path,) = NOTEBOOK_ROOT.glob(f"{prefix}_*.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert len(notebook["cells"]) == count
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None
                assert cell["outputs"] == []
            assert not re.search(r"C:[/\\]Users[/\\]", "".join(cell["source"]))
