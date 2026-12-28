---
title: Blood flow direction
parent: Guides
nav_order: 8
---

# Blood flow direction

A directed graph says which way the blood runs in each vessel. It is the input for a flow simulation. You choose where blood
enters (**sources**) and where it leaves (**sinks**), and VascGraph works out the rest.

The easiest way is the [browser interface](browser.md#4-set-the-blood-flow-direction), where you see and check each source and sink.

## In Python

```python
import vascgraph

graph = vascgraph.extract("vessels.nii.gz").largest_part()

found = vascgraph.suggest_openings(graph, "arteries")
sources = [o.node for o in found if o.role == "source"]
sinks = [o.node for o in found if o.role == "sink"]

flow = graph.directed(sources, sinks)
print(flow)
flow.save("vessels_directed.npz")
```

**Check the suggestions before you use them.** `vascgraph.view(graph=flow)` shows them in the browser. They come from vessel widths
and from where the scan cuts a vessel off:

| `vessels=` | Suggests |
|---|---|
| `"arteries"` | The wide ends are sources, the other ends sinks |
| `"veins"` | The wide ends are sinks, the other ends sources |
| `"both"` | The wide ends, without a role, because the shape does not tell an artery from a vein. Ends with the same `tree` belong together |

To save a reason with each place, pass `notes`, a list such as `[{"node": 12, "reason": "carotid artery", "confidence": "high"}]`, to
`graph.directed`. To change something, call `graph.directed` again with other lists.

`vascgraph.ask_ai(graph, "both", "mouse cortex, z = 0 is the brain surface")` asks an AI model instead. It
[sends measurements of the graph](browser.md#ask-ai) to Anthropic and needs your own paid key in `ANTHROPIC_API_KEY`.

## On the command line

The app, Python and this command use the same functions, so they give the same result.

```
vascgraph flow graph.npz --suggest --vessels arteries
vascgraph flow graph.npz directed.npz --suggest --vessels arteries
vascgraph app directed.npz
```

The first line only lists the suggestions with their node numbers and reasons. The second makes and saves the directed graph, and the
third shows it.

To change it, use the saved file as the input. What you do not mention stays:

```
vascgraph flow directed.npz directed.npz --source 12 --remove 57
```

Where arteries and veins are in one scan, set the sources yourself and make every other end a sink:

```
vascgraph flow graph.npz --ends
vascgraph flow graph.npz directed.npz --source 12 --others sink
```

[Command line](command-line.md#vascgraph-flow) lists all options.

## What the directed graph holds

It has everything the graph has. Each row of `edges` goes from the upstream node to the downstream node, and there is more:

| Name | Holds |
|---|---|
| `flow.sources`, `flow.sinks` | Node numbers |
| `flow.levels` | Branching level of each edge: 1 from a source, one more after each branch point, 0 where no source is connected |
| `flow.carries` | False in a dead end, where no blood can flow from a source to a sink |
| `flow.certain` | True where the sources and sinks alone fix the direction |
| `flow.flow`, `flow.pressure` | Share of the blood in each edge, and pressure from 1 to 0 at each node. None without sinks |
| `flow.info["openings"]` | Why each source and sink was chosen, when that was noted |

All of it is in the saved `.npz` and `.json` files, and `vascgraph.load` brings it back. [Output files](files.md#directed-graphs)
lists what the other formats keep.

`flow.without_dead_ends()` leaves out the vessels that carry nothing.

## How the direction is found

- **With sources and sinks**, the pressure is set to 1 at every source and 0 at every sink, and each vessel resists the flow by its
  length and radius (Poiseuille). Blood runs from high to low pressure. Networks with loops, such as capillaries, need this.
- **With sources alone**, blood runs away from the nearest source. This suits a tree of arteries.
- **With sinks alone**, blood runs to the nearest sink, for veins. The levels then count from there.

In a tree, the sources and sinks fix every direction. In a loop, the direction depends on the radii too, so an error in a radius can
turn it round. `flow.certain` tells the two apart.

> **The flow and pressure here are not a simulation.** They assume the same pressure at all sources, the same at all sinks, and blood
> of constant viscosity. Use them for the directions, and set real pressures in your simulation.

Broken vessels in the graph look like ends, so blood stops there. [Join them by hand](editing.md) where it matters.
