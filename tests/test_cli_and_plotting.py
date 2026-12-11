import json

from hsdetector.augment import cli_main as aug_cli
from hsdetector.llm_eval import cli_main as llm_cli
from hsdetector.plotting import generate_all_figures
from hsdetector.preprocessing import get_project_root


def test_llm_and_augmentation_cli_dry_runs(capsys):
    llm_cli(["--model", "gemma3:12b", "--prompt-name", "mixed_few_shot", "--dry-run"])
    out1 = capsys.readouterr().out
    assert "[DRY-RUN]" in out1
    assert "gemma3:12b" in out1

    aug_cli(["--dry-run"])
    out2 = capsys.readouterr().out
    assert "[DRY-RUN]" in out2
    assert "gpt-4o" in out2


def test_generate_all_figures_into_tmp(tmp_path):
    root = get_project_root()
    paths = generate_all_figures(root / "results", tmp_path)
    assert len(paths) == 3
    for p in paths:
        assert p.exists() and p.stat().st_size > 20_000


def test_demo_notebook_is_clean_and_colab_free():
    nb_path = get_project_root() / "notebooks" / "demo_hsdetector.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        assert "google.colab" not in src
        assert "/content/" not in src
        assert "notebook_login" not in src
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
