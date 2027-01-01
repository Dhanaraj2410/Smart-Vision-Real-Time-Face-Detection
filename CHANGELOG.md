# Smart Vision Changelog

## Unreleased

### Changed
- Expanded setup, testing, troubleshooting, and deployment documentation.
- Documented Docker Compose setup and health-check troubleshooting.
- Default confidence threshold lowered to 0.45 for live, image, and video detection.
- Default minimum face size lowered to 8 source pixels across config, models, forms, detector, processor, streaming options, and UI controls.
- Live detector input capped at 960 px on the long side (was 640x480 fixed).
- Balanced processing profile keeps full-frame input up to 1280 px and uses 1280 px tiles.
- Detection outlines now use `draw_face_box`: a high-contrast black stroke with a colored inner box.
- `draw_face_box` is shared by live, image, and video annotation paths.

### Added
- Versioned JSON exports for filtered session history and individual detection sessions.
- `detection/processing.draw_face_box` helper for clipped, high-contrast face outlines.
- Unit tests for scaled box edge mapping, balanced-profile native input, tracker ID stability, and small-face live defaults.
- Migration `0006_small_face_detection_defaults` resetting stored `min_face_size` defaults to 8.
- Project guides for contribution, testing, deployment, security, privacy, and detection interfaces.
