# Security policy

## Scope

BlockWatch is an offline research library. It has no network code, no
authentication and no service surface. The realistic risks are:

* **Untrusted datasets.** `load_deepsense_scenario` parses third-party CSV and
  image paths. It does not execute content, but it does read paths from the
  manifest. Do not point it at a directory you do not trust.
* **Pickle checkpoints.** `BlockagePredictor.load` uses `torch.load`. Only load
  checkpoints you produced or that ship with the package. Loading a hostile
  pickle executes arbitrary code; this is a PyTorch property, not specific to
  BlockWatch.
* **Adapters.** `carla_adapter` and `sionna_adapter` connect to external
  processes when explicitly enabled. They are import-guarded and inert by
  default.

## Reporting

Open a private security advisory on GitHub, or email the maintainers. Please do
not open a public issue for a vulnerability.

## Supported versions

Only the latest minor release receives fixes.
