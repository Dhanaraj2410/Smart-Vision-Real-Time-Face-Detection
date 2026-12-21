# Contributing

## Development setup

Create a virtual environment and install the project dependencies:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` for local settings. The SQLite fallback is intended
for development and test runs; use MySQL for production.

## Development checks

Before opening a pull request, run:

```powershell
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test
python -m unittest discover -s tests -v
node --check static/js/live_detection.js
```

Keep changes focused and add or update tests for behavior changes.
