# Detection interfaces

## Health endpoints

- `GET /healthz/` returns liveness status.
- `GET /readyz/` verifies database and media-write readiness.

Health checks are unauthenticated operational endpoints. Protect operational
details in the deployment configuration if the probe responses include
sensitive diagnostics.

## Image detection

Image upload and detection endpoints are rooted under `/detect/api/images/`.
Responses include an image result identifier, face count, and optional
processed-image download and save operations.

## Video detection

Video jobs are created under `/detect/api/videos/jobs/`. The API exposes job
status, original/processed media, and a processed download.

Job identifiers should be treated as opaque values. Retain only the identifiers
returned for your visitor session and avoid relying on undocumented URL
patterns.

## Live WebRTC

Browser live detection uses WebRTC SDP offer and ICE candidate endpoints under
`/detect/api/webrtc/`. The server runs the OpenCV pipeline and returns annotated
frames without exposing the visitor's temporary identity in public media URLs.
