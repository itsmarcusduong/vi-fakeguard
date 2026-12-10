import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("kaggle_job", ROOT / "scripts" / "kaggle_job.py")
kaggle_job = importlib.util.module_from_spec(_spec)
sys.modules["kaggle_job"] = kaggle_job  # dataclasses look the module up by name
_spec.loader.exec_module(kaggle_job)

SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def demo_job(monkeypatch):
    job = kaggle_job.Job("scripts/run_demo.py", "dev", ("results/demo.json",))
    monkeypatch.setitem(kaggle_job.JOBS, "m0_demo", job)


def test_build_writes_valid_script_and_metadata(tmp_path, demo_job):
    out = kaggle_job.build("m0_demo", SHA, "someone", tmp_path / "k")
    code = (out / "run.py").read_text(encoding="utf-8")
    ast.parse(code)  # generated kernel must be valid Python
    assert repr(SHA) in code and "scripts/run_demo.py" in code
    assert "github.com/itsmarcusduong/vi-fakeguard.git" in code
    meta = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/vi-fakeguard-m0-demo"
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "false"


@pytest.mark.parametrize("sha", ["abc123", SHA.upper(), SHA[:-1] + "g"])
def test_build_rejects_non_full_sha(tmp_path, demo_job, sha):
    with pytest.raises(ValueError):
        kaggle_job.build("m0_demo", sha, "u", tmp_path)


def test_unknown_job_raises():
    with pytest.raises(KeyError, match="unknown job"):
        kaggle_job.get_job("nope")


def test_info_prints_kernel_gpu_and_outputs(capsys, demo_job):
    assert kaggle_job.main(["info", "--job", "m0_demo", "--user", "u"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["kernel=u/vi-fakeguard-m0-demo", "gpu=false", "outputs=results/demo.json"]


def test_every_experiment_script_is_registered():
    # GPU jobs run through the Kaggle registry, CPU jobs through the eval workflow.
    eval_workflow = (ROOT / ".github" / "workflows" / "eval.yml").read_text(encoding="utf-8")
    registered = {job.script for job in kaggle_job.JOBS.values()}
    registered |= set(re.findall(r"script=(scripts/run_\w+\.py)", eval_workflow))
    scripts = {f"scripts/{p.name}" for p in (ROOT / "scripts").glob("run_*.py")}
    assert scripts == registered
