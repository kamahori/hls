from pathlib import Path

import pytest

from hls.spec.submission import SubmissionContract, SubmissionError

SERVER_STUB = "print('fixed')\n"


def test_the_stub_is_a_fixed_file_of_the_submission(tmp_path: Path) -> None:
    contract = SubmissionContract(fixed_files=(("server.py", SERVER_STUB),))
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "server.py").write_text("print('my own server')\n")
    with pytest.raises(SubmissionError, match="server.py must be exactly"):
        contract.validate(tmp_path)
    (tmp_path / "server.py").write_text(SERVER_STUB)
    contract.validate(tmp_path)
    assert SERVER_STUB in contract.brief_section()
