import unittest
import os
import json
from src.generate_data import FencingDataGenerator

class TestFencingAnalytics(unittest.TestCase):
    def setUp(self):
        self.generator = FencingDataGenerator(seed=123)
        self.test_dir = "test_data"
        os.makedirs(self.test_dir, exist_ok=True)

    def test_data_generation_structure(self):
        sample = self.generator.generate_sample()
        self.assertIn("commentary", sample)
        self.assertIn("analytics_output", sample)
        
        analytics = json.loads(sample["analytics_output"])
        required_keys = ["weapon_type", "initiator", "action_sequence", "right_of_way_awarded", "hit_status", "final_point_recipient"]
        for key in required_keys:
            self.assertIn(key, analytics)

    def test_save_dataset(self):
        path = os.path.join(self.test_dir, "test.jsonl")
        self.generator.save_dataset(10, path)
        self.assertTrue(os.path.exists(path))
        with open(path, 'r') as f:
            lines = f.readlines()
        self.assertEqual(len(lines), 10)

if __name__ == "__main__":
    unittest.main()
