import unittest

from smart_vision.tracker import CentroidTracker, FaceTracker


class CentroidTrackerTests(unittest.TestCase):
    def test_ids_follow_nearby_faces_when_detection_order_changes(self):
        tracker = CentroidTracker(max_distance=30)
        first = tracker.update([(0, 0, 10, 10), (100, 0, 10, 10)])
        second = tracker.update([(102, 0, 10, 10), (2, 0, 10, 10)])

        self.assertEqual(first, {0: 1, 1: 2})
        self.assertEqual(second, {0: 2, 1: 1})

    def test_matching_prefers_the_closest_available_face_pair(self):
        tracker = CentroidTracker(max_distance=20)
        tracker.update([(-1, -1, 2, 2), (9, -1, 2, 2)])

        updated = tracker.update([(6, -1, 2, 2), (11, -1, 2, 2)])

        self.assertEqual(updated, {0: 1, 1: 2})

    def test_new_id_is_allocated_after_a_detection_disappears(self):
        tracker = CentroidTracker()
        first = tracker.update([(0, 0, 10, 10)])
        tracker.update([])
        next_detection = tracker.update([(0, 0, 10, 10)])

        self.assertEqual(first[0], 1)
        self.assertEqual(next_detection[0], 2)

    def test_negative_matching_distance_is_normalized_to_a_minimum(self):
        tracker = CentroidTracker(max_distance=-10)

        self.assertEqual(tracker.max_distance, 1.0)


class FaceTrackerTests(unittest.TestCase):
    def test_tracker_options_are_normalized(self):
        tracker = FaceTracker(max_distance=-10, max_disappeared=-2)

        self.assertEqual(tracker.max_distance, 1.0)
        self.assertEqual(tracker.max_disappeared, 0)


if __name__ == "__main__":
    unittest.main()
