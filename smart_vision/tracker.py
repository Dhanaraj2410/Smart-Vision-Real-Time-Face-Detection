import math


class CentroidTracker:
    """Lightweight centroid-based tracker; IDs are temporary session IDs."""

    def __init__(self, max_distance=90):
        self.next_id = 1
        self.centers = {}
        self.max_distance = max_distance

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
