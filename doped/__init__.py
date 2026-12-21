"""
``doped`` is a python package for managing solid-state defect calculations,
with functionality to generate defect structures and relevant competing phases
(for chemical potentials), interface with |ShakeNBreak|
(https://shakenbreak.readthedocs.io) for defect structure-searching (see
https://www.nature.com/articles/s41524-023-00973-1), write VASP input files for
defect supercell calculations, and automatically parse and analyse the results.
"""

import os
import warnings
from importlib.metadata import PackageNotFoundError, version

# set __version__; read by ``monty`` to record the ``doped`` version ("@version") in saved JSON files:
try:
    __version__ = version("doped")  # from package metadata (pyproject.toml)
except PackageNotFoundError:
    __version__ = "0.0.0"  # fallback for local development or if package isn't installed

_doped_dir = os.path.dirname(__file__) + os.sep
_shakenbreak_dir_regex = f"{os.sep}shakenbreak{os.sep}"
_default_formatwarning = globals().get("_default_formatwarning", warnings.formatwarning)


def _formatwarning(
    message: Warning | str, category: type[Warning], filename: str, lineno: int, line: str | None = None
) -> str:
    """
    Format ``doped`` and ``ShakeNBreak`` warnings (only) on one line, with
    their origin and category: ``package/module.py:lineno: Category: message``.
    """
    if filename.startswith(_doped_dir):
        module_path = f"doped/{filename[len(_doped_dir) :]}"
    elif _shakenbreak_dir_regex in filename:
        module_path = f"shakenbreak/{filename.rpartition(_shakenbreak_dir_regex)[2]}"
    else:
        return _default_formatwarning(message, category, filename, lineno, line)

    return f"{module_path.replace(os.sep, '/')}:{lineno}: {category.__name__}: {message}\n"


warnings.formatwarning = _formatwarning
