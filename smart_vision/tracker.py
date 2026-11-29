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

        for index, center in enumerate(new_centers):
            best_id, best_distance = None, self.max_distance
            for object_id in unused_ids:
                old = self.centers[object_id]
                distance = math.dist(center, old)
                if distance < best_distance:
                    best_id, best_distance = object_id, distance

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
            else:
                unused_ids.remove(best_id)

            assignments[index] = best_id

        self.centers = {
            assignments[i]: center for i, center in enumerate(new_centers)
        }
        return assignments
