import math


class CentroidTracker:
    """Lightweight centroid-based tracker; IDs are temporary session IDs."""

    def __init__(self, max_distance=90):
        self.next_id = 1
        self.centers = {}
        self.max_distance = max(1.0, float(max_distance))

    @staticmethod
    def center(box):
        x, y, w, h = box
        return (x + w // 2, y + h // 2)

    def update(self, boxes):
        new_centers = [self.center(box) for box in boxes]
        assignments = {}
        unused_ids = set(self.centers)
        candidate_matches = sorted(
            (
                math.dist(center, self.centers[object_id]),
                index,
                object_id,
            )
            for index, center in enumerate(new_centers)
            for object_id in unused_ids
        )

        for distance, index, object_id in candidate_matches:
            if distance >= self.max_distance:
                break
            if index not in assignments and object_id in unused_ids:
                assignments[index] = object_id
                unused_ids.remove(object_id)

        for index in range(len(new_centers)):
            if index not in assignments:
                assignments[index] = self.next_id
                self.next_id += 1

        self.centers = {
            assignments[i]: center for i, center in enumerate(new_centers)
        }
        return assignments


class FaceTracker:
    """Temporary session-only tracker using centroid distance, IoU, and brief memory."""

    def __init__(self, max_distance=110, max_disappeared=5):
        self.next_id = 1
        self.tracks = {}
        self.max_distance = max(1.0, float(max_distance))
        self.max_disappeared = max(0, int(max_disappeared))

    @staticmethod
    def center(box):
        x, y, w, h = box
        return (x + w / 2.0, y + h / 2.0)

    @staticmethod
    def iou(box_a, box_b):
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        x_left = max(ax, bx)
        y_top = max(ay, by)
        x_right = min(ax + aw, bx + bw)
        y_bottom = min(ay + ah, by + bh)
        if x_right <= x_left or y_bottom <= y_top:
            return 0.0
        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = aw * ah + bw * bh - intersection
        return intersection / union if union > 0 else 0.0

    def update(self, boxes):
        if not boxes:
            expired = []
            for track_id, info in self.tracks.items():
                info["disappeared"] += 1
                if info["disappeared"] > self.max_disappeared:
                    expired.append(track_id)
            for track_id in expired:
                del self.tracks[track_id]
            return {}

        assignments = {}
        unused_ids = set(self.tracks)
        candidates = []

        for index, box in enumerate(boxes):
            c_new = self.center(box)
            diag = max(40.0, math.hypot(box[2], box[3]))
            allowed_distance = max(self.max_distance, diag * 1.25)
            for track_id in unused_ids:
                prev_box = self.tracks[track_id]["box"]
                dist = math.dist(c_new, self.tracks[track_id]["center"])
                overlap = self.iou(box, prev_box)
                if dist < allowed_distance or overlap > 0.15:
                    score = (dist / allowed_distance) - (0.65 * overlap)
                    candidates.append((score, index, track_id))

        candidates.sort(key=lambda item: item[0])
        for _, index, track_id in candidates:
            if index not in assignments and track_id in unused_ids:
                assignments[index] = track_id
                unused_ids.remove(track_id)

        for track_id in list(unused_ids):
            self.tracks[track_id]["disappeared"] += 1
            if self.tracks[track_id]["disappeared"] > self.max_disappeared:
                del self.tracks[track_id]

        for index, box in enumerate(boxes):
            if index not in assignments:
                track_id = self.next_id
                self.next_id += 1
                assignments[index] = track_id
            else:
                track_id = assignments[index]
            self.tracks[track_id] = {
                "box": box,
                "center": self.center(box),
                "disappeared": 0,
            }
        return assignments
