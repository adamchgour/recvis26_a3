# TransCLIP upstream utilities

Source: https://github.com/MaxZanella/transduction-for-vlms
Commit: 6a9e8f3ba57a11d1c5affe248a82df56dbc7f1b8
`utils.py` is an unchanged copy of `TransCLIP_solver/TransCLIP_utils.py`.
License: AGPL-3.0 (see LICENSE). Original course files retain their existing license; this integrated TransCLIP adaptation must be used/distributed consistently with the upstream AGPL terms.

The root `transclip.py` adapter follows the zero-shot solver with no support samples or label-dependent class-count inference. It uses exact chunked top-3 cosine neighbors, explicitly excludes self (including duplicate-feature ties), runs sparse graph updates on CPU for MPS compatibility, and floors the shared diagonal variance at 1e-8 for numerical stability. All other default zero-shot settings are retained: scale 100, lambda 1, 8 initial pseudo-examples per class, 10 parameter updates and 5 assignment updates per outer iteration. This is an adaptation to SigLIP features, not an unmodified paper reproduction.
