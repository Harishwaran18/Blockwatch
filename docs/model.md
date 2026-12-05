# Models

Three architectures are provided. All are lead-time conditioned: the lead time
is an input, so one model covers 50–500 ms without retraining per horizon.

## Inputs

`x` is `(batch, history=64, beams=K)` of per-beam SNR in dB. Features are
computed inside the model (see `docs/architecture.md`), so callers pass raw dB.
`lead` is a `(batch,)` tensor in milliseconds. The fusion model additionally
takes `images` of shape `(batch, 4, 3, 48, 48)`.

## Heads

* **logit** — `p(blockage onset in (t, t+lead])`.
* **time-to-onset** — a regression head trained with a smooth-L1 loss against
  the true time to the next onset (0 for samples inside an event, clamped to
  the lead horizon). It powers the countdown in the qualitative reel and the
  `time_to_blockage_ms` field of `Prediction`.

## RF-TCN (`tcn`)

Four depthwise-separable temporal blocks (kernel 5, dilations 1/2/4/8) with
residual connections and GELU, followed by attention pooling over the beam
axis, then a two-layer head. ~35 k parameters, <1 ms per window on a laptop
CPU. This is the default and the model used in the benchmark headline.

## RF-GRU (`gru`)

A two-layer bidirectional GRU (hidden 64) over the time axis with the same beam
attention and head. Slightly more parameters, better at long-range structure,
slower on CPU.

## FusionNet (`fusion`)

RF-TCN trunk concatenated with a small CNN over 4 RGB frames sampled 100 ms
apart (32→64→128 channels, global average pool). The camera branch is
deliberately small: the scene contains a rendered pedestrian, and a large
backbone would overfit the synthetic renderer.

## Training

* Optimiser AdamW, cosine schedule, weight decay 1e-4.
* Loss: `BCEWithLogits + 0.2 * SmoothL1(tto / 500)`.
* Class imbalance handled by `pos_weight` from the training window counts.
* Early stopping on validation average precision; the best epoch is restored.
* The operating threshold is chosen on validation at a window FPR of 1% and
  stored in the checkpoint; test-time evaluation uses that frozen threshold.

## Checkpoints

`train_model` writes

```python
{
  "arch": "tcn", "state_dict": ..., "threshold": 0.43,
  "history_samples": 64, "n_beams": 16, "in_frames": 4,
  "val_metrics": {...}, "config": {...}, "dataset": {...}
}
```

`BlockagePredictor.load(path)` reconstructs the model from the payload.
`BlockagePredictor.from_pretrained()` loads the checkpoint bundled with the
package (`src/blockwatch/checkpoints/rf_tcn.pt`).

## Inference cost

Measured on a 4-core laptop CPU, batch 512, 64×16 input:

| model | forward (ms/window) |
| --- | ---: |
| `tcn` | ~0.2 |
| `gru` | ~0.6 |
| `fusion` | ~0.5 |

The streaming wrapper runs one window per call, so the per-call latency is
dominated by Python overhead (~1–2 ms), well inside a 5 ms measurement period.
