import warnings

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

NO_EQUIVALENCE_CLIQUES_WARNING_TEMPLATE = """No groups of equivalent algorithms were found in the posterior table.
CDD plot will not contain any equivalence bars."""


def describe_interpretation(
    interpretation_col: str,
    rope_value: tuple[float, float] | None = None,
    weak_threshold: float | None = None,
    equal_threshold: float | None = None,
) -> str:
    """Describe in words the rule that joins two models with an equivalence bar.

    Parameters
    ----------
    interpretation_col : str
        Column the bars were derived from, e.g. ``"weak_interpretation_raw"``
        or ``"strong_interpretation_raw"``.
    rope_value : tuple[float, float], optional
        ROPE used by the weak reading. Defaults to (0.45, 0.55).
    weak_threshold : float, optional
        Posterior mass the weak reading requires. Defaults to 0.95.
    equal_threshold : float, optional
        Upper bound on the posterior mean used by the strong reading. Defaults
        to 0.55.

    Returns
    -------
    str
        A single line naming the reading rule, drawn under the diagram.
    """
    if interpretation_col.startswith("weak"):
        if rope_value is None:
            raise ValueError("rope_value must be provided for weak interpretation")
        return (
            f"Weak interpretation: a bar joins models with "
            f"P(\u03c0 \u2208 [{rope_value[0]:g}, {rope_value[1]:g}]) "
            f"\u2265 {weak_threshold:g}"
        )
    if interpretation_col.startswith("strong"):
        if equal_threshold is None:
            raise ValueError(
                "equal_threshold must be provided for strong interpretation"
            )
        return (
            f"Strong interpretation: a bar joins models with "
            f"{1 - equal_threshold:g} \u2264 E[\u03c0] \u2264 {equal_threshold:g}"
        )
    return f"A bar joins models called equivalent by {interpretation_col!r}"


def get_bars_for_cdd(
    posterior_df: pd.DataFrame,
    models_df: pd.DataFrame,
    interpretation_col: str,
) -> list[tuple[int, int]]:
    """Calculate equivalence bars using the equivalence cliques in the posterior table."""
    # Construct Graph and find the cliques
    g = nx.Graph()

    posterior_models = set(posterior_df["left_model"]) | set(
        posterior_df["right_model"]
    )
    if posterior_models != set(models_df["model"]):
        raise ValueError(
            "The models in the posterior table do not match the models in the models table."
        )

    for _, row in posterior_df.iterrows():
        left = row["left_model"]
        right = row["right_model"]
        equiv = row[interpretation_col] == "="
        if equiv:
            g.add_edge(left, right)

    cliques = list(nx.find_cliques(g))

    # Map cliques to bars
    res = []

    for clique in cliques:
        clique_pos = models_df.loc[models_df["model"].isin(clique), "pos"]
        res.append((clique_pos.min(), clique_pos.max()))

    return res


def assign_bar_position(
    bars: list[tuple[int, int]], min_distance: int = 1
) -> list[int]:
    """Order the bars vertically to minimize the size of the plot.

    Bars are packed left to right by their start (first-fit on intervals sorted
    by their left end), which uses the minimum possible number of rows. The
    returned row ids follow the order of ``bars``.
    """
    if len(bars) == 0:
        return []

    indexed_bars = sorted(
        (
            (i, start - min_distance, end + min_distance)  # add min distance
            for i, (start, end) in enumerate(bars)
        ),
        key=lambda bar: (bar[1], bar[2]),
    )

    rows: list[tuple[int, int]] = []
    rows_assignments = [0] * len(indexed_bars)

    for task_idx, start, end in indexed_bars:
        assigned = False
        for i, (row_end_value, row_id) in enumerate(rows):
            if row_end_value < start:
                # This row is available
                rows[i] = (end, row_id)
                rows_assignments[task_idx] = row_id
                assigned = True
                break
        if not assigned:
            # No rows are available, create a new one
            new_row_id = len(rows)
            rows.append((end, new_row_id))
            rows_assignments[task_idx] = new_row_id

    return rows_assignments


def _fit_limit_to_texts(
    ax: plt.Axes, texts: list, axis: str, anchor_limit: float
) -> float:
    """Upper axis limit that keeps every text inside the axes.

    Text is sized in points, so its extent in data units depends on the limit
    being chosen. For a text anchored at ``a`` with display extent ``p`` pixels
    beyond the anchor, an axes of ``S`` pixels and a fixed lower limit ``L``,
    the upper limit ``U`` must satisfy ``a + p * (U - L) / S <= U``, i.e.
    ``U >= (a - p * L / S) / (1 - p / S)``. Falls back to ``anchor_limit`` when
    the axes is too small to hold the text, leaving it to overflow.
    """
    fig = ax.figure
    get_renderer = getattr(fig.canvas, "get_renderer", None)
    renderer = get_renderer() if get_renderer is not None else fig._get_renderer()
    axes_box = ax.get_window_extent(renderer)
    size = axes_box.height if axis == "y" else axes_box.width
    lower = ax.get_ylim()[0] if axis == "y" else ax.get_xlim()[0]
    limit = anchor_limit
    for text in texts:
        box = text.get_window_extent(renderer)
        anchor_x, anchor_y = ax.transData.transform(text.get_position())
        extent = box.y1 - anchor_y if axis == "y" else box.x1 - anchor_x
        anchor = text.get_position()[1 if axis == "y" else 0]
        if extent <= 0 or extent >= size:
            continue
        limit = max(limit, (anchor - extent * lower / size) / (1 - extent / size))
    return limit


def _plot_cdd_diagram(
    models_df: pd.DataFrame,
    bars: list[tuple[int, int]],
    bars_positions: list[int],
    bar_y_spacing: float = 0.12,
    ax: plt.Axes | None = None,
    xlabel_spacing: int = 5,
    draw_equivalence_lines_to_axis: bool = True,
    interpretation_note: str | None = None,
    fontsize: float = 8,
    label_rotation: float = 45,
    connector_kwargs: dict | None = None,
) -> plt.Axes:
    """Plot a critical difference diagram."""
    if ax is None:
        _, ax = plt.subplots()

    n_models = len(models_df)
    connector_style = {"color": "black", "linewidth": 0.5}
    connector_style.update(connector_kwargs or {})

    # Ruler at the top
    ruler_y = 0
    ax.hlines(ruler_y, 0.5, n_models + 0.5, color="black", linewidth=2)

    # Add ticks for each model
    labels = []
    for _, row in models_df.iterrows():
        pos = row["pos"]
        name = row["model"]
        # Invert so rank 1 is on the right
        inv_pos = n_models - pos + 1

        ax.vlines(inv_pos, ruler_y, ruler_y + 0.15, color="black", linewidth=1.2)
        labels.append(
            ax.text(
                inv_pos,
                ruler_y + 0.2,
                name,
                ha="left",
                va="bottom",
                fontsize=fontsize,
                rotation=label_rotation,
                rotation_mode="anchor",
            )
        )

    if len(bars) == 0:
        warnings.warn(NO_EQUIVALENCE_CLIQUES_WARNING_TEMPLATE, UserWarning)
        max_bar_pos = 0
    else:
        max_bar_pos = max(bars_positions)
        # Draw equivalence bars
        for i, (min_pos, max_pos) in enumerate(bars):
            bar_y = ruler_y - 0.4 - bars_positions[i] * bar_y_spacing

            inv_min = n_models - max_pos + 1
            inv_max = n_models - min_pos + 1

            ax.hlines(bar_y, inv_min, inv_max, color="black", linewidth=2.5, zorder=3)

            if draw_equivalence_lines_to_axis:
                ax.vlines(inv_min, bar_y, -0.25, zorder=2, **connector_style)
                ax.vlines(inv_max, bar_y, -0.25, zorder=2, **connector_style)
            else:
                ax.vlines(inv_min, bar_y, bar_y + 0.05, color="black", linewidth=1.5)
                ax.vlines(inv_max, bar_y, bar_y + 0.05, color="black", linewidth=1.5)

    # Rank numbers: 1, the multiples of ``xlabel_spacing`` and the last rank
    ranks = sorted(
        {1, n_models} | set(range(xlabel_spacing, n_models, xlabel_spacing))
    )
    for i in ranks:
        if i == n_models - 1:
            continue  # would collide with the last rank
        inv_pos = n_models - i + 1
        ax.text(
            inv_pos,
            ruler_y - 0.1,
            str(i),
            ha="center",
            va="top",
            fontsize=fontsize,
            fontweight="bold" if i in (1, n_models) else "normal",
        )

    # Clip axes
    min_bar_y = ruler_y - 0.4 - max_bar_pos * bar_y_spacing
    ax.set_xlim(0, n_models + 1)
    ax.set_ylim(min_bar_y - (0.45 if interpretation_note else 0.3), ruler_y + 0.25)
    ax.axis("off")

    # Direction of the ruler, at its two ends
    hint_y = min_bar_y - 0.1
    ax.text(0.5, hint_y, "← worse", fontsize=fontsize, style="italic", va="top")
    ax.text(
        n_models + 0.5,
        hint_y,
        "better →",
        fontsize=fontsize,
        style="italic",
        ha="right",
        va="top",
    )

    # Reading rule behind the equivalence bars
    if interpretation_note:
        ax.text(
            0.5,
            min_bar_y - 0.27,
            interpretation_note,
            fontsize=fontsize - 1,
            va="top",
        )

    # Make room for the rotated model names inside the axes, so the figure
    # does not depend on ``bbox_inches="tight"`` to show them.
    ax.set_ylim(top=_fit_limit_to_texts(ax, labels, "y", ruler_y + 0.25))
    ax.set_xlim(right=_fit_limit_to_texts(ax, labels, "x", n_models + 1))

    return ax


def plot_cdd_diagram(
    models_df: pd.DataFrame,
    posterior_df: pd.DataFrame,
    interpretation_col: str,
    ax: plt.Axes | None = None,
    bar_y_spacing: float = 0.12,
    xlabel_spacing: int = 5,
    draw_equivalence_lines_to_axis: bool = True,
    interpretation_note: str | None = None,
    fontsize: float = 8,
    label_rotation: float = 45,
    connector_kwargs: dict | None = None,
) -> plt.Axes:
    """Plot a critical difference diagram.

    Parameters
    ----------
    models_df : pd.DataFrame
        DataFrame containing model names and their ranks. Must have columns "model" and "pos
    posterior_df : pd.DataFrame
        DataFrame containing pairwise model comparisons and their interpretations. Must have columns "left_model",
        "right_model", and the specified interpretation_col.
    interpretation_col : str
        Name of the column in posterior_df that contains the interpretation of model comparisons.
    ax : plt.Axes, optional
        Matplotlib Axes to plot on. If None, a new figure and axes will be created.
    bar_y_spacing : float, optional
        Vertical spacing between equivalence bars. Default is 0.12.
    xlabel_spacing : int, optional
        Rank numbers are printed under the ruler for rank 1, the last rank and
        every multiple of this value. Default is 5.
    draw_equivalence_lines_to_axis : bool, optional
        Whether to draw equivalence lines to extend equivalence bars up to the axis.
        If False, equivalence bars will not have vertical lines connecting them to
        the axis. Default is True.
    interpretation_note : str | None, optional
        Line drawn under the diagram spelling out the rule that joins models
        with a bar. Defaults to :func:`describe_interpretation` applied to
        ``interpretation_col``; pass ``""`` to draw nothing.
    fontsize : float, optional
        Font size of the model names, rank numbers and direction hint, in
        points. The interpretation note is drawn one point smaller. Default is 8.
    label_rotation : float, optional
        Rotation of the model names, in degrees. Default is 45.
    connector_kwargs : dict | None, optional
        Style of the thin lines joining each equivalence bar to the ruler,
        passed to ``Axes.vlines`` (e.g. ``{"color": "0.6", "linestyle": ":"}``).
        Defaults to black lines of width 0.5.
    """
    if ax is not None and not isinstance(ax, plt.Axes):
        raise ValueError("ax must be a matplotlib Axes object or None.")

    bars = get_bars_for_cdd(
        posterior_df=posterior_df,
        models_df=models_df,
        interpretation_col=interpretation_col,
    )
    bars_positions = assign_bar_position(bars)
    return _plot_cdd_diagram(
        models_df=models_df,
        bars=bars,
        bars_positions=bars_positions,
        ax=ax,
        bar_y_spacing=bar_y_spacing,
        xlabel_spacing=xlabel_spacing,
        draw_equivalence_lines_to_axis=draw_equivalence_lines_to_axis,
        interpretation_note=interpretation_note,
        fontsize=fontsize,
        label_rotation=label_rotation,
        connector_kwargs=connector_kwargs,
    )
