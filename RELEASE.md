# Publishing a release

Author: Sajan Giri. License: MIT. Distribution name: stateof4.
The existing PyPI Trusted Publisher points to Calsie-ai/Stateof4, workflow
publish.yml, environment pypi.

v0.4.0.dev0 is a development version. The manually triggered workflow defaults
to build and lightweight CPU validation only. The publish job requires an
explicit publish_release input, and refuses development/prerelease versions.
No model weights, GPU benchmarks or paid APIs are used in CI. The optional
PyTorch tests are skipped when torch is absent; run them separately with an
existing CPU PyTorch installation before promoting the version.

After validation, update pyproject.toml, CITATION.cff and __init__.py together
to 0.4.0 and update the README release status. Explicitly request publication
only after review. Verify the PyPI listing and installation afterward.
