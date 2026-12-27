"""Build, compare, and evaluate scikit-learn models on tabular data."""

from __future__ import annotations

from .automl import bayaml, compare_models
from .project import Project
from .registry import list_models, register_model
from .simple import Bayaml, quick_train
from .version import __version__

__author__ = "Aditya Sarode"
__license__ = "MIT"
__GitHub__ = "https://github.com/adityassarode"
__buy_me_a_coffee__ = "https://buymeacoffee.com/adityassarode"
__Repository__ = "https://github.com/adityassarode/bayaml"
__Issues__ = "https://github.com/adityassarode/bayaml/issues"
__Instagram__ = "https://www.instagram.com/adityassarode"
__Ko_fi__ = "https://ko-fi.com/adityassarode"
__Documentation__ = "https://adityassarode.github.io/bayaml"


def info(open_website: bool = False) -> None:
    import webbrowser

    print(f"Bayaml {__version__} by {__author__}")
    print(f"Documentation: {__Documentation__}")
    print(f"Repository: {__Repository__}")
    print(f"Issues: {__Issues__}")
    if open_website:
        webbrowser.open(__Repository__)


__all__ = ["compare_models", "Project", "Bayaml", "quick_train", "bayaml", "register_model", "list_models", "__version__", "info"]
