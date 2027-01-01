# Testing

## Django tests

The Django suite covers web views, uploads, visitor scoping, health checks,
WebRTC sessions, video jobs, exports, settings, and database behavior:

```powershell
python manage.py test
```

For a faster targeted run, pass one Django test label:

```powershell
python manage.py test detection.tests
```

Use a narrower test label while iterating, then run the full suite before
merging or deploying.

## Desktop tests

Run the standalone analytics, engine, and tracker tests:

```powershell
python -m unittest discover -s tests -v
```

## Static validation

```powershell
python manage.py check
python manage.py makemigrations --check --dry-run
node --check static/js/live_detection.js
```

Run migration checks after model changes and JavaScript syntax checks after
editing browser-side scripts.

WebRTC and uploaded-video tests use synthetic frames. They validate application
behavior and do not establish face-detection accuracy against a real dataset.
