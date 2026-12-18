import json
from pathlib import Path

from satellitic.cli import build_parser, main


def test_parser_exposes_unified_command_tree():
    parser = build_parser()
    args = parser.parse_args(["analyze", "run", "scenario.json", "study.json", "--preflight-only"])
    assert args.command == "analyze"
    assert args.analyze_command == "run"
    assert args.preflight_only is True
    args = parser.parse_args(["trajectory", "stats", "run.trjx"])
    assert args.include_energy is False
    args = parser.parse_args(["trajectory", "stats", "run.trjx", "--energy"])
    assert args.include_energy is True


def test_analysis_preflight_uses_runner_and_writes_json(monkeypatch, tmp_path):
    calls = {}

    class FakeRunner:
        @classmethod
        def from_json(cls, scenario, study, **kwargs):
            calls["inputs"] = (scenario, study, kwargs)
            return cls()

        def preflight_report(self):
            return {"study_plan": {"ready": True}, "radio_pipeline": {"ready": True}}

    monkeypatch.setattr("satellitic.analysis.RadioStudyRunner", FakeRunner)
    output = tmp_path / "preflight.json"
    code = main(["analyze", "preflight", "scenario.json", "study.json", "--output", str(output)])
    assert code == 0
    assert calls["inputs"][0] == Path("scenario.json")
    assert calls["inputs"][1] == Path("study.json")
    report = json.loads(output.read_text())
    assert report["status"] == "preflight_complete"
    assert report["radio_pipeline"]["ready"] is True


def test_analysis_run_uses_study_derived_default_output(monkeypatch, tmp_path):
    calls = []

    class FakeRunner:
        @classmethod
        def from_json(cls, *args, **kwargs):
            return cls()

        def preflight_report(self):
            return {"ready": True}

        def run_to_json(self, output):
            calls.append(output)
            return output

    monkeypatch.setattr("satellitic.analysis.RadioStudyRunner", FakeRunner)
    study = tmp_path / "assessment.study.json"
    assert main(["analyze", "run", "scenario.json", str(study)]) == 0
    assert calls == [tmp_path / "assessment.study.result.json"]


def test_validate_list_reports_available_workflows(capsys):
    assert main(["validate", "list"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in report["validations"]] == ["earth-j2"]


def test_trajectory_inspect_command_reports_triplet_structure(tmp_path, capsys):
    import numpy as np
    from satellitic.iotools import TrajectoryManager

    path = tmp_path / "small.trjx"
    writer = TrajectoryManager(
        str(path), particle_types=np.array([1], dtype=np.uint8),
        particle_names=["Earth"], dt_frame=5.0, version=3,
        precision="float64", flags=TrajectoryManager.FLAG_POS | TrajectoryManager.FLAG_VEL,
    )
    writer.write_step(np.zeros((1, 3)), np.zeros((1, 3)))
    writer.close()

    assert main(["trajectory", "inspect", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["format"] == "TRJX v3"
    assert report["frames"] == 1
    assert report["particles"] == 1
    assert report["has_velocities"] is True
    assert report["has_masses"] is False
