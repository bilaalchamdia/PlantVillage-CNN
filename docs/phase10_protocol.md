# Phase 10 frozen experiment

One seed42 fresh run, Phase7 profile except model_type species_v1. Backbone and
original head initial state verified against Phase7 SHA256
2fb43f6680c1f3b2d310e13216428326e77089e334e74a2b8fcb83d343d09831.
Auxiliary linear 256→15 adds 3,855 parameters (1,187,094 total), receives pooled
features before original classifier dropout; independent init seed1042 within
fork_rng preserves original training RNG. Fourteen crop categories follow exact
39-label prefixes, plus separately named background. These are dataset crop
identities, not a botanical taxonomic certification. No inference gating.

Objective class CE + .25 species CE. Original class CE remains the scheduler,
early-stop and checkpoint tie-break metric; primary selection remains class
macro-F1. Full objective and auxiliary CE/accuracy recorded separately each epoch.
Same Protocol E, original preprocessing, cap3 sampler, AdamW, 30 maximum epochs,
loss patience6, Plateau patience2 factor.5, batch64, no augmentation. Existing
historical runs and sealed test untouched; no external images.

Initial tests verify exact old weights, RNG equivalence, original class forward,
auxiliary gradient into backbone, mapping and shapes. Suite: 84 tests pass,
two hardware-specific tests skipped. Original runner checkpoint contract retains
optimizer, both heads, scheduler and RNG. Resume must use model_type species_v1.

One fit cannot identify whether changes arise from capacity or supervision alone.
Report combined-intervention effect only. Validation was repeatedly inspected;
Cherry gains are exploratory. No replication/grid is authorised automatically.
