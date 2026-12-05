# Limitations

BlockWatch is a research prototype. The numbers in `BENCHMARK.md` are real for
the generator, and the generator is not reality. Read this before quoting any
result.

## 1. The channel is analytic, not ray-traced

The generator uses a three-path model (LOS, ground, one wall) with a
two-dimensional Fresnel aperture integral. It captures the physics that matters
for blockage timing — the body crossing the first Fresnel zone — but it does
not model

* diffuse scattering from building facades, foliage or the body itself;
* body-material properties (a person is partially transparent at 28 GHz, and
  the penetration loss is frequency- and posture-dependent);
* near-field effects when the blocker is within a few wavelengths;
* multi-bounce paths that can keep a link alive through a blockage.

The Sionna RT adapter is the intended path to close this gap. Until it is used,
absolute attenuation levels and absolute SNR values should be treated as
illustrative.

## 2. The camera is a rendered box world

Camera frames come from a pinhole projection of axis-aligned boxes at 48×48, 30
fps. The fusion model therefore learns "a coloured rectangle approaches the
line between the camera and the UE", not pedestrian appearance. **Do not expect
the camera branch to transfer to real imagery without fine-tuning.** The RF
branch is the transferable one; that is why the DeepSense evaluation is RF-only.

The camera is also placed at the UE side with a known, fixed geometry. A real
deployment has unknown extrinsics and occlusion; neither is modelled.

## 3. Labels are model-derived

Onsets are defined by the simulated LOS attenuation crossing 10 dB. That is a
*definition*, not ground truth about "the link is dead". The independent audit
(`blockwatch verify-labels`) checks that every labelled onset coincides with the
body actually intersecting the direct ray, and reports the distribution of the
geometric lead time, but it cannot validate the 10 dB choice itself.

The ambiguous band `[6, 10)` dB is excluded from the negative class. This is a
deliberate guard zone, not a claim that 6–10 dB attenuation is harmless.

## 4. Scene diversity is narrow

* One street-canyon topology: straight road, two parallel walls, BS at 1.7–2.1 m.
* Pedestrian speeds 0.9–1.4 m/s; no groups, no cyclists, no crowds.
* UE is a car at 10–55 m; no hand-held blocking, no rain, no snow.
* 16 beams over 120°; no codebook optimisation.

Models trained here will overfit these statistics. The per-episode split
prevents scene leakage but does not create diversity.

## 5. The policy simulator is optimistic

* Beam switching is 2 ms and DC activation 1 ms. Real implementations add
  scheduling, RRC and core-network delays.
* The best alternative beam is known from the measured trace (an oracle for
  *which* beam). The predictor decides only *when* to switch.
* Interference, load, and backhaul are not modelled. A dual-connectivity leg is
  assumed to be available on demand.
* RLF is defined as outage > 50 ms, not as an actual 3GPP RLF event.

The relative comparison (reactive vs proactive) is meaningful; the absolute
interruption numbers are a lower bound.

## 6. DeepSense transfer is pending

The adapter is implemented and tested on a schema-faithful synthetic fixture.
The real-data transfer number is **not yet measured** and is reported as
`open`. When it is measured, expect a domain gap: 60 GHz vs 28 GHz, 64 beams vs
16, different frame rates, and derived rather than measured labels.

## 7. Class imbalance and event counting

Only ~2–3% of windows are positive. Window-level TPR at 1% FPR is therefore
much lower than event-level TPR; the benchmark reports both and headline claims
use the event-level number. An event counts as detected if *any* alarm lands in
the lead window, which is the operationally relevant quantity but is more
forgiving than per-sample accuracy.

That definition also inflates event TPR as the window grows: at 1% window FPR a
memoryless alarm already reaches 18% of events at 100 ms and 45% at 300 ms, just
by firing often enough. The benchmark therefore prints a **chance TPR** column
(`1 - (1 - FPR)^(L/dt)`) next to the measured one. Read the 300–500 ms rows as
"does the model fire *somewhere* in a long window", not as a 500 ms forecast.

## 8. Not a 3GPP implementation

The reactive baseline approximates TS 38.321 BFD/BFR. It does not implement
timers at the MAC layer, RRC reconfiguration, or the full RLF procedure. It is a
faithful *abstraction* for comparing policies, not a conformance test.
