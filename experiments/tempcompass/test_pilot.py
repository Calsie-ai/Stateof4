"""Tiny CPU-only checks; no video/model downloads."""
import unittest
import numpy as np
from prepare import select_rows, answer_letter, MODES
from extract import Summary, sample_indices
from prompt import evidence_variant, make_prompt
from evaluate import score


class PilotTest(unittest.TestCase):
    def test_sampling(self):
        rows=[dict(dim=d,video_id=f"{d}{i}",row_id=i*2+j)
              for d in ("speed","direction") for i in range(4) for j in range(2)]
        a=select_rows(rows,("speed","direction"),2,3,41)
        self.assertEqual(len(a),6)
        self.assertEqual(len({r["video_id"] for r in a}),4)
        self.assertEqual(a,select_rows(rows,("speed","direction"),2,3,41))
        self.assertEqual(sample_indices(3,8),[0,1,2])

    def test_matched_evidence(self):
        s=Summary((2,2),2,bins=2,regions=2)
        s.update(0,0,np.zeros((2,2)),np.zeros((2,2)))
        s.update(1,33,np.array([[3,1],[0,2]]),np.array([[250,0],[0,250]]))
        summary=s.export()
        d=evidence_variant(summary,"D_binary_time")
        e=evidence_variant(summary,"E_stateof4")
        self.assertEqual(d["bins"],e["bins"])
        c=evidence_variant(summary,"C_binary")
        self.assertEqual(c["bins"][1]["counts"],[[0,1],[0,1],[1,0],[1,0]])
        self.assertEqual(c["bins"][1]["transitions"],[[0,2],[0,0]])
        self.assertIn("Question?",make_prompt("Question?",[],e))

    def test_scoring(self):
        self.assertEqual(answer_letter("A. moving left"),"A")
        cases=[dict(case_id="q001",dim="speed")]
        pred=[dict(case_id="q001",mode=m,answer="A" if m!="B_frames" else "") for m in MODES]
        report=score(cases,{"q001":"A"},pred)
        self.assertEqual(report["paired_all_modes_count"],0)
        self.assertEqual(report["modes"]["E_stateof4"]["overall"]["correct"],1)
        self.assertEqual(report["modes"]["B_frames"]["overall"]["answered"],0)


if __name__=="__main__":
    unittest.main()
