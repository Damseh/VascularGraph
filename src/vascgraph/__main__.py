"""Command line: vascgraph vessels.nii.gz graph.csv"""

from __future__ import annotations

import argparse
import sys
import warnings

from . import MODELS, __version__, extract, read_volume, save_volume, segment, supported_formats, tools


def _three(kind, word):
    def read(text):
        try:
            v = tuple(kind(t) for t in text.split(","))
        except ValueError:
            v = ()
        if len(v) != 3 or min(v) <= 0:
            raise argparse.ArgumentTypeError(
                f"expected {word} as X,Y,Z, such as {'0.5,0.5,2' if kind is float else '512,512,200'}"
            )
        return v

    return read


def _scales(text):
    try:
        return tuple(float(t) for t in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected resolutions such as 1,0.5") from None


def _choice(text):
    return int(text) if text.isdecimal() else text


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["app"]:
        from .web import main as app

        return app(argv[1:])
    if argv[:1] and argv[0] in tools.COMMANDS:
        return tools.COMMANDS[argv[0]](argv[1:])
    p = argparse.ArgumentParser(prog="vascgraph", description="Turn a 3D vessel volume into a graph.",
                                epilog="Other commands: vascgraph app [file] opens the browser interface, "
                                "check tests the installation, demo runs a sample scan, samples lists them, and "
                                "batch does many scans, compare scores a graph against a known one, edit changes a vessel map or a graph, and flow sets where blood enters and "
                                "leaves and saves a directed graph. "
                                "Each has its own --help.")  # fmt: skip
    p.add_argument(
        "volume",
        help=f"vessel map: a folder of slices, DICOM or OME-Zarr, or a file: {' '.join(supported_formats())} .raw",
    )
    p.add_argument("graph", help="output: .csv (two tables), .npz, .json, .graphml, .vtp or .swc")
    p.add_argument(
        "--spacing",
        type=_three(float, "the voxel size"),
        metavar="X,Y,Z",
        help="voxel size; replaces the one in the file",
    )
    p.add_argument("--unit", help="name of the length unit")
    p.add_argument("--threshold", type=float, default=0, help="voxels above this are vessel (default 0)")
    p.add_argument("--grid", type=float, help="side of the working voxels (default: the finest spacing)")
    p.add_argument("--size", type=_three(int, "the size"), metavar="X,Y,Z", help="size of a .raw file")
    p.add_argument("--dtype", default="uint8", help="voxel type of a .raw file (default uint8)")
    p.add_argument("--channel", type=_choice, help="channel to read, as a number from 0 or a name")
    p.add_argument("--time", type=_choice, help="time point to read, or z if they are really slices")
    p.add_argument("--image", type=_choice, help="image to read when the file holds several")
    p.add_argument("--level", type=int, default=0, help="1, 2, ... read a smaller copy (OME-Zarr, Imaris)")
    p.add_argument(
        "--block", type=int, default=100, help="block side in voxels; smaller needs less memory (default 100)"
    )
    p.add_argument("--margin", type=int, default=16, help="overlap around a block (default 16)")
    p.add_argument(
        "--mask",
        metavar="FILE",
        help="keep only what is inside this mask, such as a brain mask that leaves out the skull; "
        "it has the same voxels as the volume, with values above 0 inside",
    )
    p.add_argument(
        "--mask-grow",
        type=float,
        default=0,
        metavar="N",
        help="move the border of the mask outwards by N, in the unit of the voxel size",
    )
    g = p.add_argument_group("raw images", 'find the vessels first; needs pip install "vascgraph[segment]"')
    g.add_argument(
        "--segment", choices=list(MODELS), help="the input is a raw image: segment it with this model"
    )
    g.add_argument("--dark", action="store_true", help="vessels are darker than their surroundings")
    g.add_argument("--probability", type=float, default=0.5, help="lower finds more vessels (default 0.5)")
    g.add_argument("--scales", type=_scales, metavar="LIST",
                   help="resolutions to segment at; 1,0.5 helps with wide vessels (default 1)")  # fmt: skip
    g.add_argument("--save-vessels", metavar="FILE", help="also save the vessel map, as .nii or .nii.gz")
    p.add_argument(
        "--largest-part",
        action="store_true",
        help="keep only the largest connected part of the graph, and leave out the small separate pieces",
    )
    p.add_argument(
        "--node-spacing",
        type=float,
        metavar="N",
        help="put the nodes at equal distances along each vessel, N voxels apart",
    )
    p.add_argument("--surface", metavar="FILE", help="also save smooth vessel walls, as .glb, .ply or .stl")
    p.add_argument("--threads", type=int, help="processor threads (default: all)")
    p.add_argument("--basic", action="store_true", help="leave out the accuracy steps")
    p.add_argument("--quiet", action="store_true", help="print nothing but errors")
    p.add_argument("--version", action="version", version=f"vascgraph {__version__}")
    a = p.parse_args(argv)
    if not a.graph.lower().endswith((".csv", ".npz", ".json", ".graphml", ".vtp", ".swc")):
        p.error("the output must end in .csv, .npz, .json, .graphml, .vtp or .swc")

    if a.segment and (a.threshold or a.grid):
        p.error("--threshold and --grid are for segmented input; use --probability with --segment")
    if not a.segment and (a.dark or a.save_vessels or a.scales or a.probability != 0.5):
        p.error("--dark, --save-vessels, --scales and --probability need --segment")
    if a.save_vessels and not a.save_vessels.lower().endswith((".nii", ".nii.gz")):
        p.error("--save-vessels must end in .nii or .nii.gz")
    if not 0 <= a.mask_grow < float("inf"):
        p.error("--mask-grow must be 0 or more")
    if a.mask_grow and not a.mask:
        p.error("--mask-grow needs --mask")

    if a.node_spacing is not None and not 0 < a.node_spacing < float("inf"):
        p.error("--node-spacing must be above zero")
    if a.surface and not a.surface.lower().endswith((".glb", ".ply", ".stl")):
        p.error("--surface must end in .glb, .ply or .stl")

    live = sys.stderr.isatty() and not a.quiet

    def progress(stage, done, total):
        print(f"\r{stage:9s}{100 * done // max(total, 1):4d}%", end="", file=sys.stderr, flush=True)

    try:
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always", UserWarning)
            volume = read_volume(
                a.volume, shape=a.size, dtype=a.dtype, channel=a.channel, time=a.time, image=a.image, level=a.level
            )  # fmt: skip
            if not a.quiet:
                print(volume, file=sys.stderr)
            spacing, unit, mask = a.spacing, a.unit, dict(mask=a.mask, mask_grow=a.mask_grow)
            if a.segment:
                volume = segment(
                    volume, model=a.segment, spacing=spacing, unit=unit, threshold=a.probability,
                    vessels="dark" if a.dark else "bright", scales=a.scales or (1.0,), progress=progress if live else None, **mask,
                )  # fmt: skip
                spacing, unit, mask = None, None, {}  # the segmentation carries them
                if a.save_vessels:
                    save_volume(volume, a.save_vessels)
            graph = extract(
                volume, spacing=spacing, unit=unit, threshold=a.threshold, grid=a.grid, accuracy=not a.basic,
                block=a.block, margin=a.margin, threads=a.threads, progress=progress if live else None, **mask,
            )  # fmt: skip
            if live:
                print("\r" + " " * 20 + "\r", end="", file=sys.stderr)
            if a.largest_part:
                graph = graph.largest_part()
            if a.node_spacing:
                graph = graph.resample(a.node_spacing)
            files = graph.save(a.graph)
            if a.surface:
                files.append(graph.surface().save(a.surface))
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, MemoryError) as e:
        print(f"vascgraph: {e or type(e).__name__}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nvascgraph: stopped", file=sys.stderr)
        return 130
    if not a.quiet:
        for n in notes:
            print(f"note: {n.message}", file=sys.stderr)
        if a.largest_part:
            kept = graph.info["largest_part"]
            print(
                f"kept the largest of {kept['parts']} connected parts, with {kept['length_share']:.1%} of the length",
                file=sys.stderr,
            )
        print(
            f"{graph}\nin {graph.info['seconds']:.2f} s; wrote {', '.join(map(str, files))}", file=sys.stderr
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
