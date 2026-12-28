"""A raw MR angiogram of a whole head. A brain mask keeps scalp and skull from being taken for vessels."""

import vascgraph

name = "mra-kitware"  # from the data of the VascGraph paper; or "mra-head", which is free to share (CC0)
scan = vascgraph.sample(name)
print(scan)
print("licence:", vascgraph.SAMPLES[name].licence)

# For your own scan, a program such as SynthStrip makes the mask: mask="brain.nii.gz", with mask_grow=3 (mm)
mask = vascgraph.sample_mask(name)

result = vascgraph.process(
    scan,
    "results",
    segment="vesselsim",  # made for whole heads; its licence (CC BY 4.0) allows any use when you name the source
    segment_options=dict(mask=mask),
)
print(result.graph)
print("files:", *result.files, sep="\n  ")
