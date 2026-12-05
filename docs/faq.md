# FAQ

### Is this real data?

No. The default generator is an analytic model: three paths, Fresnel
diffraction, Rician fading, synthetic beams and rendered boxes. It is
*physically grounded*, not measured. The DeepSense 6G adapter is the path to
real data, and its results are reported in a separate section.

### Why not just use CARLA and Sionna?

Because the generator must run offline, on a CPU, in CI, from a pinned seed.
CARLA needs a server and a GPU-class renderer; Sionna RT needs Mitsuba and a
scene. Both are supported through adapters for users who have them, but the
default path cannot depend on them.

### Why is window-level TPR only ~60% when event TPR is ~90%?

Only the last few windows before an onset carry the signature, and the boundary
between "blockage in 101 ms" and "blockage in 99 ms" is one sample wide. A
missed window next to a detected one does not mean the event is missed. Event
TPR (any alarm inside the lead window) is the operationally meaningful number,
so it is the headline. Both are reported.

### Why exclude 6–10 dB attenuation from the negative class?

A pedestrian crossing at the edge of the Fresnel zone produces 6–9 dB of
attenuation and never becomes a labelled event. Those windows look like weak
positives but are labelled negative, which caps the achievable TPR at a 1% FPR.
Excluding the ambiguous band makes the task well-posed. This is a guard zone,
not a claim that 6–10 dB is harmless — `docs/limitations.md` says so.

### Why is the camera branch so small?

The camera sees rendered boxes. A large backbone would memorise the renderer.
The RF branch is the transferable one, and the DeepSense evaluation is RF-only
for that reason.

### Can I use my own beam traces?

Yes.

```python
from blockwatch import BlockagePredictor

predictor = BlockagePredictor.from_pretrained()
pred = predictor.predict(my_snr_db, lead_ms=100)   # (T, K) or (T,)
```

The model accepts any number of beams and resamples nothing; feed it the last
64 samples at your measurement period. If your period is far from 5 ms,
retrain — the time-difference features are scaled for 5 ms.

### How do I retrain on my own data?

Write a dataset directory with the same layout as `docs/dataset.md`
(`manifest.json`, `snr.npy`, `atten.npy`, `episodes.json`) and run
`blockwatch train --dataset <dir> --arch tcn`. The loader only needs those
files.

### Does it work at other carriers?

The physics functions take `carrier_ghz`, so 24–40 GHz works out of the box. The
trained checkpoint is 28 GHz; at another carrier the Fresnel radius changes, so
retrain on regenerated data.

### Why is the reactive baseline sometimes 0 ms?

If the serving beam never falls 6 dB below its pre-event baseline, no BFD is
declared and the link survives. That is correct: a shallow event does not kill
the link. The median is over all events, including those.

### How do I cite it?

See `CITATION.cff`.

### Is it on PyPI?

The package builds as `blockwatch-mmwave`. `pip install blockwatch-mmwave`
once published; the import name is `blockwatch`.
