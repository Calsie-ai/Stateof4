import csv
import tempfile
import unittest
from pathlib import Path

from prepare import MODES, write_json
from run_hf import load_plan, save_predictions, trial_messages


class TestHFPlan(unittest.TestCase):
    def test_matched_plan_and_journal_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            video, image = base/"clip.mp4", base/"ref.jpg"
            video.touch()
            image.touch()
            rows = []
            for mode in MODES:
                prompt = base/(mode+".txt")
                prompt.write_text("Question? A. yes B. no", encoding="utf-8")
                rows.append(dict(case_id="q001", mode=mode, prompt=str(prompt),
                    attachments=[str(video if mode=="A_video" else image)]))
            write_json(base/"uploads_local.json", rows)
            plan = load_plan(base)
            self.assertEqual(trial_messages(plan[0])[0]["content"][0]["type"], "video")
            self.assertEqual(trial_messages(plan[-1])[0]["content"][0]["type"], "image")
            path = base/"predictions.csv"
            save_predictions(path, plan, {("q001","A_video"): {
                "answer":"A","latency_ms":12,"input_tokens":100}})
            with path.open(newline="", encoding="utf-8") as f:
                preds = list(csv.DictReader(f))
            self.assertEqual(len(preds),5)
            self.assertEqual(preds[0]["answer"],"A")
            self.assertEqual(preds[-1]["answer"],"")
            second = base/"other.jpg"
            second.touch()
            rows[-1]["attachments"]=[str(second)]
            write_json(base/"uploads_local.json", rows)
            with self.assertRaisesRegex(ValueError,"unmatched"):
                load_plan(base)


if __name__ == "__main__":
    unittest.main()
