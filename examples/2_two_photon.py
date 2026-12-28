"""A raw two-photon stack: find the vessels, make the graph, save, and check it against vessels marked by hand."""

import vascgraph

scan = vascgraph.sample("two-photon")  # or vascgraph.read_volume("your_stack.tif"), or .oir, .czi, .lif, ...
print(scan)

result = vascgraph.process(
    scan,
    "results",
    segment="vesselfm",
    segment_options=dict(scales=(1, 0.5)),  # also look at half resolution, because some vessels are wide
    extract_options=dict(margin=24),  # at least the largest vessel radius, in voxels
)
print(result.graph)
print("files:", *result.files, sep="\n  ")

# The hand-made vessel map is not used above. It only tells how good the result is.
by_hand = vascgraph.extract(vascgraph.sample("two-photon-map"), margin=24)
score = vascgraph.compare(result.graph, by_hand)
print(f"{score['recall']:.0%} of the vessel length marked by hand was found")
print(f"{score['precision']:.0%} of the graph lies on a vessel marked by hand")
