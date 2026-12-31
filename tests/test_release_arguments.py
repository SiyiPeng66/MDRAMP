"""CLI-only checks. No model, dataset, or command handler is needed."""

import sys
from unittest.mock import Mock

import pytest

import main as entry
from mdramp import release_cli


@pytest.mark.parametrize("action", ["calibrate", "predict", "generate"])
@pytest.mark.parametrize("threads", ["0", "-1", "invalid"])
def test_invalid_threads_exit_before_runtime(monkeypatch, capsys, action, threads):
    argv = ["main.py", action, "--model", "fixture.json", "--threads", threads]
    if action in {"predict", "calibrate"}:
        argv.extend(["--input", "unused"])
    monkeypatch.setattr(sys, "argv", argv)
    runtime = Mock(side_effect=AssertionError("unexpected runtime setup"))
    monkeypatch.setattr(release_cli.torch, "set_num_threads", runtime)
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "Traceback" not in error
    message = error.rstrip().splitlines()[-1]
    if threads in {"0", "-1"}:
        assert message.endswith("error: --threads must be a positive integer")
    else:
        assert "--threads" in message and "invalid int value" in message
    runtime.assert_not_called()


@pytest.mark.parametrize("args", [[], ["--threads", "1"]])
def test_generate_routes_to_stub_only(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["main.py", "generate", "--model", "fixture.json", *args])
    monkeypatch.setattr(release_cli.torch, "set_num_threads", Mock())
    monkeypatch.setattr(release_cli.torch, "manual_seed", Mock())
    stub = Mock()
    monkeypatch.setattr(release_cli, "run_generate", stub)
    assert entry.main() == 0
    stub.assert_called_once()
    parsed = stub.call_args.args[0]
    assert parsed.action == "generate"
    assert parsed.model == "fixture.json"
    assert parsed.threads == (1 if args else 2)
    assert "Completed:" in capsys.readouterr().out


@pytest.mark.parametrize("action", ["calibrate", "predict", "generate"])
@pytest.mark.parametrize("option", [[], ["--model", "legacy-alias"]])
def test_model_is_required_and_cannot_be_an_alias(monkeypatch, capsys, action, option):
    args = ["main.py", action, *option]
    if action != "generate":
        args.extend(["--input", "unused"])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2
    assert "--model" in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("args", [[], ["--help"]])
def test_train_only_lists_research_subcommands(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["main.py", "train", *args])
    monkeypatch.setattr(release_cli, "main", Mock(side_effect=AssertionError("release command")))
    assert entry.main() == 0
    assert "python main.py train " in capsys.readouterr().out
