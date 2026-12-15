"""Commande « docqa-web » : lance l'interface Streamlit."""

import sys
from pathlib import Path


def main() -> None:
    from streamlit.web import cli as streamlit_cli

    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("app.py"))]
    sys.exit(streamlit_cli.main())
