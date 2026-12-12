
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent

# Create directories
directories = [
    "data/raw",
    "data/interim",
    "data/processed",
    "notebooks",
    "docs/data_dictionary",
    "models",
    "src"
]

for directory in directories:
    path = ROOT / directory
    path.mkdir(parents=True, exist_ok=True)
    print(f"[DIR] {directory}")

# Create Jupyter notebooks
notebooks = [
    "01_data_understanding",
    "02_data_validation",
    "03_eda",
    "04_preprocessing",
    "05_feature_engineering",
    "06_classification",
    "07_regression",
    "08_clustering"
]

for name in notebooks:
    path = ROOT / "notebooks" / f"{name}.ipynb"

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "title",
                "metadata": {},
                "source": [
                    "# SahaMind - " + name[3:].replace("_", " ").title()
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    if not path.exists():
        path.write_text(
            json.dumps(notebook, indent=4),
            encoding="utf-8"
        )
        print(f"[NOTEBOOK] {name}.ipynb")

# Create project files
files = {
    "README.md": "# SahaMind\n\nMental Health Machine Learning Project.\n",
    "requirements.txt": ""
}

for filename, content in files.items():
    path = ROOT / filename

    if not path.exists():
        path.write_text(content, encoding="utf-8")
        print(f"[FILE] {filename}")

print("\nSahaMind project structure created successfully!")
print(f"Location: {ROOT}")
