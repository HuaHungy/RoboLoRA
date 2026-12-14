"""Eval-only exports must load without weakening training resume validation."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import latest_checkpoint


class EvalCheckpointTests(unittest.TestCase):
    def test_eval_only_checkpoint_and_training_state(self):
        settings = {"config_name": "router", "joint_repo": "ten500"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "checkpoints/router/model/10000"
            (ckpt / "params").mkdir(parents=True)
            (ckpt / "assets/ten500").mkdir(parents=True)
            (ckpt / "_CHECKPOINT_METADATA").write_text("{}")
            norm = ckpt / "assets/ten500/norm_stats.json"
            norm.write_text("{}")
            self.assertEqual(latest_checkpoint(root, 10000, settings, require_train_state=False), ckpt)
            with self.assertRaises(FileNotFoundError):
                latest_checkpoint(root, 10000, settings)
            (ckpt / "train_state").mkdir()
            self.assertEqual(latest_checkpoint(root, 10000, settings), ckpt)
            norm.unlink()
            with self.assertRaises(FileNotFoundError):
                latest_checkpoint(root, 10000, settings, require_train_state=False)


if __name__ == "__main__":
    unittest.main()
