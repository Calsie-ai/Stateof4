import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from prepare import MODES, write_json
from run_hf import decode_video_cv2, load_plan, save_predictions, trial_messages, validate_context, option_labels, option_token_ids


class TestHFPlan(unittest.TestCase):
    def test_answer_labels_and_consistent_single_tokens(self):
        prompt = "Question?\nA. left\nB. right\nC. still\n\nAttached visual frames, in chronological order:\nD. ignored"
        labels = option_labels(prompt)
        self.assertEqual(labels, ["A", "B", "C"])
        with self.assertRaises(ValueError):
            option_labels("Question without options")
        fake = SimpleNamespace(
            encode=lambda text, add_special_tokens: [ord(text.strip())],
            decode=lambda ids: chr(ids[0]))
        prefix, ids = option_token_ids(fake, labels)
        self.assertEqual(prefix, " ")
        self.assertEqual(ids, {"A": 65, "B": 66, "C": 67})

    def test_context_guard_includes_generation_budget(self):
        validate_context(8176, 16, 8192)
        with self.assertRaisesRegex(ValueError, 'exceed context'):
            validate_context(8177, 16, 8192)

    def test_opencv_video_sample_preserves_source_indices(self):
        import numpy as np

        class Capture:
            index = -1
            released = False
            def isOpened(self):
                return True
            def get(self, prop):
                return {1: 150, 2: 30}[prop]
            def grab(self):
                self.index += 1
                return self.index < 150
            def retrieve(self):
                return True, np.full((2, 3, 3), self.index, dtype=np.uint8)
            def release(self):
                self.released = True

        cap = Capture()
        fake = SimpleNamespace(VideoCapture=lambda path: cap, CAP_PROP_FRAME_COUNT=1,
                               CAP_PROP_FPS=2, COLOR_BGR2RGB=3,
                               cvtColor=lambda frame, code: frame)
        with patch.dict("sys.modules", {"cv2": fake}):
            frames, meta = decode_video_cv2("example.mp4", 8)
        self.assertEqual(frames.shape, (8, 2, 3, 3))
        self.assertEqual(meta["frames_indices"], [0, 21, 42, 63, 85, 106, 127, 149])
        self.assertEqual(frames[:, 0, 0, 0].tolist(), meta["frames_indices"])
        self.assertEqual(meta["duration"], 5)
        self.assertTrue(cap.released)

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
