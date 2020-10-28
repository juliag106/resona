import re

import resona


def test_version_is_pep440_ish():
    assert isinstance(resona.__version__, str)
    assert re.match(r"^\d+\.\d+\.\d+", resona.__version__)


def test_version_exported():
    assert "__version__" in resona.__all__
