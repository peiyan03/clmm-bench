"""Tests for the project-wide ``clmm-check`` dispatcher."""

from clmm_bench.data import check


def _fake_registry(calls, *, exit_code=0):
    def runner(argv):
        calls.append(list(argv))
        return exit_code

    return {
        "dune": check.Check("dune", "fake dune check", True, runner),
        "data": check.Check("data", "planned data check", False, None),
    }


def test_help_returns_success_and_lists_checks(monkeypatch, capsys):
    monkeypatch.setattr(check, "_REGISTRY", _fake_registry([]))

    assert check.main(["--help"]) == 0

    out = capsys.readouterr().out
    assert "clmm-check" in out
    assert "dune" in out
    assert "data" in out
    assert "planned" in out


def test_no_args_runs_available_checks_and_reports_planned(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(check, "_REGISTRY", _fake_registry(calls))

    assert check.main([]) == 0

    assert calls == [[]]
    out = capsys.readouterr().out
    assert "running all available checks" in out
    assert "Planned checks" in out


def test_leading_flag_targets_default_check(monkeypatch):
    calls = []
    monkeypatch.setattr(check, "_REGISTRY", _fake_registry(calls))

    assert check.main(["--quick"]) == 0

    assert calls == [["--quick"]]


def test_named_check_forwards_remaining_args(monkeypatch):
    calls = []
    monkeypatch.setattr(check, "_REGISTRY", _fake_registry(calls))

    assert check.main(["dune", "--quick"]) == 0

    assert calls == [["--quick"]]


def test_planned_and_unknown_checks_return_code_2(monkeypatch):
    monkeypatch.setattr(check, "_REGISTRY", _fake_registry([]))

    assert check.main(["data"]) == 2
    assert check.main(["missing"]) == 2


def test_run_all_propagates_available_check_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(check, "_REGISTRY", _fake_registry(calls, exit_code=1))

    assert check.main([]) == 1
    assert calls == [[]]
