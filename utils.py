





def plot_mineral_overlay(
    mineral_id: np.ndarray,
    band_depth: np.ndarray,
    legend_colors: Union[Dict[int, str], Iterable[str]],
    *,
    code_map_csv: Optional[Path] = None,   # <-- pass CSV path here
    extent: Optional[Tuple[float, float, float, float]] = None,
    crs: Optional[str] = "EPSG:4326",
    max_brightness_depth: float = 1.0,
    gamma: float = 0.7,
    alpha_min: float = 1.00,
    alpha_max: float = 1.00,
    dim_basemap_alpha: float = 0.0,
    basemap_source=None,
    exclude_zero: bool = True,
    show_gradient_legend: bool = True,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
) -> plt.Axes:
    """Plots mineral overlay with optional gradient legend and metadata from CSV."""
    # --- load mineral metadata if provided
    mineral_names = {}
    if code_map_csv and Path(code_map_csv).exists():
        df = pd.read_csv(code_map_csv)
        if "index" in df.columns and "mineral_name" in df.columns:
            mineral_names = dict(zip(df["index"], df["mineral_name"]))
        else:
            print("⚠️  CSV missing required columns ('index', 'mineral_name').")
    elif code_map_csv:
        print(f"⚠️  CSV not found at {code_map_csv}")

    # --- validity checks
    if mineral_id.shape != band_depth.shape:
        raise ValueError("mineral_id and band_depth must have the same shape")

    h, w = band_depth.shape
    valid = np.isfinite(band_depth) & np.isfinite(mineral_id) & (band_depth >= 0)
    if not np.any(valid):
        raise ValueError("No valid pixels to plot.")

    # normalize depth with gamma
    depth = np.clip((np.clip(band_depth, 0, None) / max_brightness_depth), 0, 1)
    depth = np.power(depth, gamma).astype(np.float32)

    # =========================
    # DESCENDING-BY-PIXEL ORDER
    # =========================
    # mask used for counting per-mineral pixels (respect exclude_zero)
    count_mask = valid & (~(mineral_id == 0) if exclude_zero else True)
    codes_present, code_counts = np.unique(mineral_id[count_mask], return_counts=True)
    counts_dict = {int(c): int(n) for c, n in zip(codes_present, code_counts)}

    # --- color assignment (now ordered by counts descending in all cases)
    if isinstance(legend_colors, dict):
        # keep only codes that are both present and in the provided dict
        present_codes = [int(c) for c in counts_dict.keys() if int(c) in legend_colors]
        # order by pixel count desc
        ordered_codes = sorted(present_codes, key=lambda c: counts_dict[c], reverse=True)
        # build color map in that order
        mineral_to_color = {
            int(code): mcolors.to_rgb(legend_colors[int(code)])
            for code in ordered_codes
        }
    else:
        # iterable of colors → assign to top-N codes by pixel count
        color_list = [mcolors.to_rgb(c) for c in legend_colors]
        # take top K codes by pixel count
        top_codes = sorted(counts_dict.keys(), key=lambda c: counts_dict[c], reverse=True)
        ordered_codes = [int(c) for c in top_codes[:len(color_list)]]
        mineral_to_color = {code: color_list[i % len(color_list)] for i, code in enumerate(ordered_codes)}

    # --- compose RGBA
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    mineral_mask = np.zeros((h, w), dtype=bool)
    for code, base_rgb in mineral_to_color.items():
        m = valid & (mineral_id == code)
        if np.any(m):
            mineral_mask |= m
            rgb[m] = depth[m, None] * np.array(base_rgb, dtype=np.float32)[None, :]

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[mineral_mask] = np.clip(depth[mineral_mask] * (alpha_max - alpha_min) + alpha_min, alpha_min, alpha_max)
    rgba = np.dstack([rgb, alpha])
    outline_mask = _make_outline(mineral_mask)

    # --- figure
    created_fig = False
    if ax is None:
        created_fig = True
        fig, ax = plt.subplots(figsize=(10, 8))
    else:
        fig = ax.figure
    ax.set_aspect("equal")

    # --- draw overlay + basemap
    if extent is None or crs is None:
        ax.imshow(rgba, origin="upper", zorder=6)
        xlabel, ylabel = "X", "Y"
        subtitle = "Minerals (no CRS → no basemap)"
    else:
        xmin, xmax, ymin, ymax = extent
        ax.imshow(rgba, origin="upper", extent=(xmin, xmax, ymin, ymax), zorder=6)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        xlabel, ylabel = "Longitude", "Latitude"
        if _HAS_CX and basemap_source is not None:
            try:
                cx.add_basemap(ax, crs=crs, source=basemap_source, zoom="auto")
                if dim_basemap_alpha > 0:
                    ax.imshow(np.zeros((2, 2, 3)), origin="upper", extent=(xmin, xmax, ymin, ymax),
                              alpha=dim_basemap_alpha, zorder=5)
                ax.imshow(rgba, origin="upper", extent=(xmin, xmax, ymin, ymax), zorder=6)
            except Exception as e:
                ax.text(0.01, 0.99, f"Basemap fetch failed: {e}", transform=ax.transAxes,
                        va="top", ha="left", fontsize=8,
                        bbox=dict(fc="white", ec="none", alpha=0.7))

    # --- labels and title
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # --- gradient legend (uses ordered_codes sorted by area)
    if show_gradient_legend and ordered_codes:
        panel = fig.add_axes([0.83, 0.12, 0.15, 0.76])
        panel.axis("off")

        pad_y, n_items = 0.02, len(ordered_codes)
        row_h = (1.0 - 2 * pad_y) / max(n_items, 1)
        swatch_h = row_h * 0.55
        label_x, label_w, gap_x = 0.00, 0.44, 0.02
        sw_x, sw_w = label_x + label_w + gap_x, 1.00 - (label_x + label_w + gap_x)

        panel.text(0.0, 1.0, "Minerals by area (desc)", va="top", ha="left",
                   fontsize=10, fontweight="bold")

        for i, mineral_val in enumerate(ordered_codes):
            base_rgb = mineral_to_color[int(mineral_val)]
            name = mineral_names.get(int(mineral_val), f"Mineral {int(mineral_val)}")
            y_top = 1.0 - pad_y - (i + 1) * row_h

            panel.text(label_x, y_top + 0.65 * row_h, name,
                       va="center", ha="left", fontsize=9, zorder=10,
                       bbox=dict(facecolor="white", alpha=0.85, pad=1.5, edgecolor="none"))

            sw_ax = panel.inset_axes([sw_x, y_top + (row_h - swatch_h) * 0.5, sw_w, swatch_h])
            grad = np.linspace(0, 1, 256)[None, :]
            ramp = np.repeat(grad[..., None], 3, axis=2) * np.array(base_rgb)[None, None, :]
            sw_ax.imshow(ramp, aspect="auto", origin="upper", extent=(0, 1, 0, 1))
            sw_ax.set_yticks([])
            sw_ax.set_xticks([0, 1])
            sw_ax.set_xticklabels(["0", "1"], fontsize=8)
            for spine in sw_ax.spines.values():
                spine.set_visible(True)

        panel.text(0.0, 0.0, "Band Depth", va="bottom", ha="left", fontsize=8, color="0.3")

    # === overlay with Top-4 mineral percentages (unchanged, auto-uses ordering) ===
    try:
        total = int(mineral_mask.sum())
        if total > 0:
            perc = [(code, (counts_dict.get(int(code), 0) * 100.0 / total)) for code in ordered_codes]
            top4 = perc[:4]
            lines = [f"{mineral_names.get(c, f'Mineral {c}')} — {p:.1f}%" for c, p in top4 if p > 0]
            if lines:
                txt = "Top 4 by area\n" + "\n".join(lines)
                ax.text(
                    0.01, 0.99, txt,
                    transform=ax.transAxes,
                    va="top", ha="left",
                    fontsize=9,
                    bbox=dict(fc="white", ec="0.6", alpha=0.85, boxstyle="round,pad=0.4"),
                    zorder=20,
                )
    except Exception:
        pass

    return ax
