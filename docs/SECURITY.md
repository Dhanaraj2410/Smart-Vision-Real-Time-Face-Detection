# Security

## Secret handling

Never commit `.env`, database credentials, TURN secrets, or Django signing keys.
Use platform secret managers in production and rotate secrets deliberately.

Limit access to secret stores and audit secret changes. If a secret is exposed,
rotate it and review logs for unauthorized use.

## Media protection

Screenshots and recordings are private to the visitor or authorized account that
owns them. Keep generated media outside public static directories and serve it
through Django authorization views.

## Privacy and consent

Face IDs are temporary tracker labels, not identity recognition. Smile output is
a visual pattern result, not a reliable emotion measurement.

Obtain consent before recording people and follow applicable retention and
privacy requirements. Use privacy blur for demonstrations or recordings.

## Upload and network limits

Keep upload size, duration, frame, session, and visitor limits enabled in
production. Review proxy and firewall rules for HTTPS signaling and WebRTC UDP
or TURN traffic.
