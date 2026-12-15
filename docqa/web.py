"""Commande « docqa-web » : lance l'interface Streamlit."""

import sys
from pathlib import Path

STREAMLIT_OPTIONS = [
    "--client.toolbarMode=minimal",  # pas de bouton « Deploy »
    "--browser.gatherUsageStats=false",
    "--theme.primaryColor=#4F46E5",
]


def main() -> None:
    from streamlit.web import cli as streamlit_cli

    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("app.py")), *STREAMLIT_OPTIONS]
    sys.exit(streamlit_cli.main())
