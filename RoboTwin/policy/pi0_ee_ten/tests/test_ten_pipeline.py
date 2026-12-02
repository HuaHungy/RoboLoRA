from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from common import JOINT, TASKS, build_config, config_name, latest_checkpoint, read_settings
from train_loop import should_save


class TenTaskPipelineTests(unittest.TestCase):
    def test_config_and_checkpoint_retention_schedule(self):
        settings = read_settings()
        self.assertEqual(len(TASKS), 10)
        self.assertEqual(tuple(settings['tasks']), TASKS)
        self.assertEqual(settings['episodes_per_task'], 10)
        self.assertEqual(settings['batch_size'], 32)
        self.assertEqual(settings['num_train_steps'], 5000)
        self.assertEqual(settings['save_interval'], 1000)
        self.assertEqual(settings['keep_period'], 1000)
        self.assertEqual(
            [step for step in range(1, 5001) if should_save(step, 5000, 1000)],
            [1000, 2000, 3000, 4000, 5000],
        )

    def test_openpi_config_uses_merged_ten_task_repo(self):
        settings = read_settings()
        cfg = build_config(JOINT, settings, HERE / 'runs/_test')
        self.assertEqual(cfg.data.repo_id, 'robotwin_ten_pi0_ee_subset10_seed42')
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(cfg.keep_period, 1000)
        self.assertEqual(cfg.policy_metadata['training_tasks'], list(TASKS))
        self.assertEqual(cfg.policy_metadata['training_recipe'], 'openpi_pi0_lora_official_freeze_v1')

    def test_eval_export_can_omit_train_state_but_resume_cannot(self):
        settings = read_settings()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'checkpoints' / config_name(JOINT) / 'model/5000'
            (path / 'params').mkdir(parents=True)
            (path / '_CHECKPOINT_METADATA').write_text('{}')
            stats = path / 'assets' / settings['joint_repo_id'] / 'norm_stats.json'
            stats.parent.mkdir(parents=True)
            stats.write_text('{}')
            with self.assertRaises(FileNotFoundError):
                latest_checkpoint(tmp, JOINT, 5000, settings)
            self.assertEqual(
                latest_checkpoint(tmp, JOINT, 5000, settings, require_train_state=False), path
            )

if __name__ == '__main__':
    unittest.main()
