# Stateof4 research manuscript (author-review draft)

This branch contains an exploratory research paper and reproducibility supplement. It retains the separate TempCompass research implementation without changing the primary library or publishing workflow.

- [Manuscript](manuscript.md): classical four-state semantics, software architecture, experimental observations, negative results, limitations and literature.
- [Reproducibility guide](REPRODUCIBILITY.md): pinned software and model revisions, PyPI artifact provenance, small checks, opt-in benchmark instructions and artifact checklist.
- [Reported results](evidence/reported_results.csv) and [evidence notes](evidence/README.md): machine-readable transcription of reported metrics, not original result logs.

Author: Sajan Giri. Software license: MIT. No claim of peer review, physical four-state hardware, energy advantage, universal model speedup or improved reasoning is made. This is an author-review draft, not a published scientific article. The repository is a source of runnable code and documented observations; independent replication still requires the missing raw artifact provenance.

## Optional PDF build

On Linux with DejaVu fonts installed (`/usr/share/fonts/truetype/dejavu`) and Python ReportLab available, run `python paper/render_pdf.py` from the repository root. The rendered PDF is written to `output/pdf/Stateof4_Research_Paper_Draft.pdf`. Building the paper is independent of the Stateof4 package and does not run any benchmark, GPU inference, or download model weights.
