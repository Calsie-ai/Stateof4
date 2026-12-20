# Publishing a release

Author: Sajan Giri. License: MIT. Distribution name: stateof4.
The existing PyPI Trusted Publisher points to Calsie-ai/Stateof4, workflow publish.yml, environment pypi.

The v0.3.0 workflow is manually triggered from GitHub Actions and builds the distribution, runs bounded CPU unit tests (NumPy only), validates metadata, and publishes using Trusted Publishing. It does not install vision models or run GPU benchmarks. The optional PyTorch tests are skipped when torch is absent; run them locally with an existing CPU PyTorch installation before publishing. Trigger only after review. Check the resulting PyPI version and install using an isolated environment.
