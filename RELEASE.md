# Publishing a release

Author: Sajan Giri. License: MIT. Distribution name: stateof4.
The existing PyPI Trusted Publisher points to Calsie-ai/Stateof4, workflow
publish.yml, environment pypi.

The v0.5.0.dev0 source is an unreleased tensor-interface and temporal-attention development build. The manually triggered workflow
defaults to build and lightweight CPU validation only. The publish job
requires an explicit publish_release input, and refuses development and
prerelease versions. No model weights, GPU benchmarks or paid APIs are used
in CI. Optional PyTorch unit tests are skipped when torch is absent; see
the separate author-reported CPU smoke tests in docs/validation_v0.4.0.md.

Run the workflow with publish_release=false to build and validate. After
review, select publish_release=true to explicitly publish the final version.
Verify the PyPI project version and installation afterward.
