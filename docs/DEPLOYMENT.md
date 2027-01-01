# Deployment

## Container deployment

The included Compose stack starts MySQL, Redis, Django/Uvicorn, and a Celery
worker. Generate a local environment file before starting it:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Set strong values for `SECRET_KEY`, `DB_PASSWORD`, and
`MYSQL_ROOT_PASSWORD`. Use persistent volumes for MySQL and private media.

Back up MySQL and private media separately, and test restore procedures before
production use.

## Production settings

Set `DEBUG=False` and configure `ALLOWED_HOSTS`,
`CSRF_TRUSTED_ORIGINS`, and all `DB_*` values. The application requires HTTPS
for browser camera access and secure visitor cookies.

Terminate HTTPS with valid certificates and redirect HTTP requests to HTTPS.
Forward the original scheme to Django so secure-cookie and CSRF behavior is
computed correctly.

Run Django validation and migrations before serving traffic:

```bash
python manage.py check --deploy
python manage.py migrate --noinput
python manage.py collectstatic --noinput
```

Back up the database before applying migrations, and verify migrations in a
staging environment with production-like data when possible.

## Reverse proxy and WebRTC

Terminate TLS at the reverse proxy and forward to Uvicorn. Configure firewall,
UDP, TURN, and proxy timeouts for long-lived WebRTC connections. Keep one
Uvicorn worker per process; live peer state is process-local.

Configure proxy read and send timeouts above the expected duration of live
sessions, and ensure WebSocket and HTTP upgrade traffic is forwarded.

Development startup through `python manage.py runserver` uses the same ASGI
application as explicit Uvicorn startup, and therefore supports WebRTC.

Mount `MEDIA_ROOT` on private persistent storage. Media is served through
Django authorization views rather than public static storage.
