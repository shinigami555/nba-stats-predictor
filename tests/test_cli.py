import subprocess
import sys


def test_other_commands_do_not_load_scikit_learn():
    code = "import sys, nba_predictor.cli; sys.exit('sklearn' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
