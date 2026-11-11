import importlib.util
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_all.py"


def _load_run_all():
    spec = importlib.util.spec_from_file_location("run_all", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_all"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_smoke_runs_whole_pipeline(prepared_tmp, capsys):
    run_all = _load_run_all()
    t0 = time.perf_counter()
    code = run_all.main(["--smoke"], root=prepared_tmp.root)
    elapsed = time.perf_counter() - t0
    out = capsys.readouterr().out
    assert code == 0, out
    reports = [line for line in out.splitlines() if line.strip().endswith("REPORT.md")]
    assert reports, out
    assert Path(reports[-1].strip()).is_file()
    assert elapsed < 120
