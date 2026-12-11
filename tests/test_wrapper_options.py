"""The wrapper's copy of monkeybiz's flags is what scripts/gen_wrapper_options.py generates."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _generator():
    path = REPO / "scripts" / "gen_wrapper_options.py"
    spec = importlib.util.spec_from_file_location("gen_wrapper_options", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wrapper_options_match_the_parser():
    gen = _generator()
    assert gen.TARGET.read_text() == gen.render(), (
        "wrapper/monkeybiz_docker/_monkeybiz_options.py is out of date: run "
        "python scripts/gen_wrapper_options.py"
    )


def test_every_monkeybiz_flag_reaches_the_wrapper():
    from monkeybiz.cli.parser import build_parser

    gen = _generator()
    _, mounted, groups = gen.collect()
    listed = {f for g in groups for o in g["options"] for f in o["flags"]}
    for action in build_parser()._actions:
        if action.dest in gen.MOUNTED:
            continue
        assert set(action.option_strings) <= listed, action.option_strings
