"""Shared Matplotlib styling and complete legends for artifact top-down views."""
from __future__ import annotations

import textwrap

import numpy as np


def _figure():
    """Create a borderless Agg canvas without process-global pyplot state."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 8), facecolor="white", edgecolor="none", linewidth=0)
    FigureCanvasAgg(figure)
    return figure


def topdown_figure(xyz: np.ndarray, colors: np.ndarray):
    """Draw title-free, height-ordered vertices without changing their colors."""
    figure = _figure()
    axes = figure.subplots()
    axes.set_facecolor("white")
    if len(xyz):
        axes.scatter(xyz[:, 0], xyz[:, 1], c=colors / 255.0, s=0.3,
                     linewidths=0, edgecolors="none")
    axes.axis("equal")
    axes.axis("off")
    return figure, axes


def topdown_legend(groups: list[dict], *, instance_chips: bool = False):
    """Pack entries into height-bounded columns on a separate, frameless canvas.

    Colors are normalized RGB values. Instance entries retain a label above rows
    of circular markers; semantic entries use one matching circle next to a label.
    Return the legend figure, displayed groups and number of legend columns.
    """
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
    from matplotlib.patches import Circle

    figure = _figure()
    if not groups:
        return figure, [], 0
    renderer = figure.canvas.get_renderer()
    points_per_pixel = 72 / figure.dpi
    # Retain the main subplot's column height without sharing its canvas.
    available = (figure.subplotpars.top - figure.subplotpars.bottom) * figure.get_figheight() * 72 - 16
    displayed, lanes, lane, height = [], [], [], 0.0
    for group in groups:
        # Bound a marker block so a large class can continue in another column.
        for start in range(0, max(1, len(group["colours"])), 512):
            name = group["name"]
            colours = group["colours"][start:start + 512]
            displayed.append({"name": name, "colours": colours})
            label = TextArea("\n".join(textwrap.wrap(name, width=35) or [name]),
                             textprops={"fontsize": 8})
            if instance_chips:
                rows = max(1, (len(colours) + 15) // 16)
                chips = DrawingArea(min(16, len(colours)) * 10.5, rows * 10.5, 0, 0)
                for index, colour in enumerate(colours):
                    row, column = divmod(index, 16)
                    chips.add_artist(Circle((column * 10.5 + 5.25,
                                             (rows - row - 1) * 10.5 + 5.25),
                                            radius=np.sqrt(30) / 2,
                                            facecolor=colour, edgecolor="none", linewidth=0))
                block = VPacker(children=[label, chips], align="left", pad=0, sep=3)
            else:
                marker = DrawingArea(16, 8, 0, 0)
                marker.add_artist(Circle((8, 4), radius=np.sqrt(30) / 2,
                                         facecolor=colours[0], edgecolor="none", linewidth=0))
                block = HPacker(children=[marker, label], align="center", pad=0, sep=6.4)
            block.set_figure(figure)
            block_height = block.get_window_extent(renderer).height * points_per_pixel
            if lane and height + 4 + block_height > available:
                lanes.append(lane)
                lane, height = [], 0.0
            height += (4 if lane else 0) + block_height
            lane.append(block)
    lanes.append(lane)
    columns = [VPacker(children=items, align="left", pad=0, sep=4) for items in lanes]
    content = HPacker(children=columns, align="top", pad=0, sep=16)
    legend = AnchoredOffsetbox(loc="center left", child=content, pad=0, borderpad=0,
                               bbox_to_anchor=(0, 0.5), bbox_transform=figure.transFigure,
                               frameon=False, prop={"size": 8})
    legend.patch.set_edgecolor("none")
    legend.patch.set_linewidth(0)
    figure.add_artist(legend)
    return figure, displayed, len(lanes)


def save_topdown(figure, path, *, metadata: dict | None = None, dpi: float = 300) -> None:
    """Save without borders, trimming the equal-aspect axes' white plot margins."""
    from io import BytesIO

    from PIL import Image, ImageChops
    from PIL.PngImagePlugin import PngInfo

    options = dict(format="png", dpi=dpi, bbox_inches="tight", pad_inches=0,
                   facecolor="white", edgecolor="none", metadata=metadata)
    if not figure.axes:
        figure.savefig(path, **options)
        return
    # Tight figure cropping still includes the axes' automatic data margins.
    # Crop the rendered pixels to keep edge markers intact and retain XY scale.
    with BytesIO() as buffer:
        figure.savefig(buffer, **options)
        buffer.seek(0)
        with Image.open(buffer) as rendered:
            background = Image.new("RGB", rendered.size, "white")
            bounds = ImageChops.difference(rendered.convert("RGB"), background).getbbox()
            text = PngInfo()
            for key, value in rendered.text.items():
                text.add_text(key, value)
            rendered.crop(bounds).save(path, format="PNG", pnginfo=text,
                                       dpi=rendered.info["dpi"])
