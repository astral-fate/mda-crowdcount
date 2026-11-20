import os
import subprocess
import sys

from conftest import ROOT


def hidden_with(env_value):
    env = dict(os.environ, MDA_HIDDEN=env_value) if env_value is not None else {k: v for k, v in os.environ.items() if k != "MDA_HIDDEN"}
    code = "import sys; sys.path.insert(0, 'src'); import train; print(train.HIDDEN['20260911_1100'], train.HIDDEN.get('20260905_1124'))"
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip()


def test_default_hidden_unchanged():
    assert hidden_with(None) == "['cam_B', 'cam_G'] None"


def test_override_sets_source_hidden():
    assert hidden_with("20260911_1100=cam_D") == "['cam_D'] None"
    assert hidden_with("20260905_1124=cam_D") == "['cam_B', 'cam_G'] ['cam_D']"
