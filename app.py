"""
app.py -- Project 4 (part b) Streamlit frontend.
UI     : the image is uploaded ONCE in the sidebar; the method and its settings are chosen
         in the sidebar too. "Compare two methods" shows two results side by side.
Methods : K-Means, Region Growing, Otsu, Optimal (iterative), Spectral (multi-level),
          Local thresholding, Agglomerative clustering, Mean Shift
          (all maths is in engine.cpp -> engine.dll)

Compile the engine first (64-bit, same bitness as your Python):
    g++ -O2 -shared -static -o engine.dll engine.cpp
    (or MSVC:  cl /O2 /EHsc /LD engine.cpp /Fe:engine.dll)
Run:
    streamlit run app.py

Python only does: file decoding (PIL), array hand-off (numpy), display (Streamlit).
No OpenCV and no image processing happens in Python.
"""
import ctypes
import os

import numpy as np
import streamlit as st
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Engine loading (ctypes)
# ----------------------------------------------------------------------------
u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")

# threshold method ids (must match engine.cpp)
M_OTSU, M_ITERATIVE = 0, 1


@st.cache_resource
def load_engine():
    # Python 3.8+ on Windows does not search PATH for a DLL's dependencies,
    # so add the engine folder and the MinGW compiler folder explicitly.
    if hasattr(os, "add_dll_directory"):
        dirs = [HERE]
        import shutil
        gpp = shutil.which("g++")
        if gpp:
            dirs.append(os.path.dirname(gpp))
        for d in dirs:
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
    for name in ("engine.dll", "libengine.so", "engine.so", "engine.dylib"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
            except OSError as e:
                st.error(f"Found {name} but could not load it: {e}\n\n"
                         "Rebuild fully static with a 64-bit compiler:\n\n"
                         "`g++ -O2 -shared -static -o engine.dll engine.cpp`")
                st.stop()
            break
    else:
        return None

    lib.rgb_to_gray.argtypes = [u8, ctypes.c_int, ctypes.c_int, u8]
    lib.rgb_to_gray.restype = None

    lib.kmeans_segment.argtypes = [
        u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
        u8, i32, f32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.kmeans_segment.restype = ctypes.c_int

    lib.region_grow.argtypes = [
        u8, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32, ctypes.c_int, ctypes.c_double, u8, i32,
    ]
    lib.region_grow.restype = ctypes.c_long

    lib.brightest_seeds.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, i32]
    lib.brightest_seeds.restype = ctypes.c_int

    lib.histogram_peak_seeds.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int, i32]
    lib.histogram_peak_seeds.restype = ctypes.c_int

    # ---- thresholding ----
    lib.global_threshold.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     u8, i32, f64]
    lib.global_threshold.restype = ctypes.c_int

    # ---- spectral / local thresholding ----
    lib.spectral_threshold.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_double, u8, u8, i32, i32, i32, f64,
                                       ctypes.POINTER(ctypes.c_double)]
    lib.spectral_threshold.restype = ctypes.c_int

    lib.spectral_recursive.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                       ctypes.c_int, ctypes.c_int, u8, i32, i32,
                                       i32, ctypes.POINTER(ctypes.c_int), i32, ctypes.POINTER(ctypes.c_int),
                                       i32, ctypes.c_int]
    lib.spectral_recursive.restype = ctypes.c_int

    lib.local_threshold.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_double, ctypes.c_int, ctypes.c_int, u8, u8]
    lib.local_threshold.restype = ctypes.c_int

    # ---- agglomerative / mean shift ----
    lib.agglomerative_segment.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                          u8, i32, f32, i32, f64, i32]
    lib.agglomerative_segment.restype = ctypes.c_int

    lib.resize_area.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                u8, ctypes.c_int, ctypes.c_int]
    lib.resize_area.restype = None

    lib.mean_shift_segment.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                       u8, u8, i32, f64]
    lib.mean_shift_segment.restype = ctypes.c_int
    return lib


# ----------------------------------------------------------------------------
# Thin wrappers around the engine
# ----------------------------------------------------------------------------
def to_gray(lib, rgb):
    h, w, _ = rgb.shape
    out = np.empty((h, w), np.uint8)
    lib.rgb_to_gray(np.ascontiguousarray(rgb), w, h, out)
    return out


def run_kmeans(lib, img, k, init_mode, max_iter, restarts, seed):
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else 3
    src = np.ascontiguousarray(img)
    out = np.empty_like(src)
    labels = np.empty((h, w), np.int32)
    centers = np.empty((k, ch), np.float32)
    sse, iters = ctypes.c_double(), ctypes.c_int()
    rc = lib.kmeans_segment(src, w, h, ch, k, init_mode, max_iter, restarts, seed,
                            out, labels, centers, ctypes.byref(sse), ctypes.byref(iters))
    if rc != 0:
        raise RuntimeError(f"kmeans_segment failed (code {rc})")
    return out, labels, centers, sse.value, iters.value


def run_region_grow(lib, img, seeds, threshold):
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else 3
    src = np.ascontiguousarray(img)
    out = np.empty_like(src)
    labels = np.empty((h, w), np.int32)
    s = np.ascontiguousarray(np.array(seeds, dtype=np.int32).reshape(-1))
    assigned = lib.region_grow(src, w, h, ch, s, len(seeds), float(threshold), out, labels)
    if assigned < 0:
        raise RuntimeError(f"region_grow failed (code {assigned})")
    return out, labels, assigned


def run_global_threshold(lib, gray, method):
    h, w = gray.shape
    src = np.ascontiguousarray(gray)
    out = np.empty((h, w), np.uint8)
    hist = np.zeros(256, np.int32)
    curve = np.full(256, np.nan, np.float64)
    t = lib.global_threshold(src, w, h, method, out, hist, curve)
    if t < 0:
        raise RuntimeError(f"global_threshold failed (code {t})")
    return out, int(t), hist, curve


def run_spectral(lib, gray, method, n_classes, smooth, prom_rel=0.05):
    h, w = gray.shape
    src = np.ascontiguousarray(gray)
    out = np.empty((h, w), np.uint8)
    labels = np.empty((h, w), np.uint8)
    hist = np.zeros(256, np.int32)
    thr = np.full(16, -1, np.int32)
    peaks = np.full(16, -1, np.int32)
    means = np.zeros(16, np.float64)
    sep = ctypes.c_double()
    nt = lib.spectral_threshold(src, w, h, method, n_classes, smooth, float(prom_rel), out, labels,
                                hist, thr, peaks, means, ctypes.byref(sep))
    if nt < 0:
        raise RuntimeError(f"spectral_threshold failed (code {nt})")
    return dict(out=out, labels=labels, hist=hist, thr=[int(t) for t in thr[:nt]],
                peaks=[int(p) for p in peaks if p >= 0], means=means[:nt + 1].copy(),
                sep=sep.value)


SPEC_MAX_REGIONS = 50000          # rows of the region table the engine fills


def run_spectral_recursive(lib, gray, smooth, prom_rel, min_region, max_depth):
    """Recursive thresholding on connected regions (engine: spectral_recursive)."""
    h, w = gray.shape
    src = np.ascontiguousarray(gray)
    out = np.empty((h, w), np.uint8)
    labels = np.empty((h, w), np.int32)
    hist = np.zeros(256, np.int32)
    thr, peaks = np.full(2, -1, np.int32), np.full(16, -1, np.int32)
    n_thr, n_peaks = ctypes.c_int(), ctypes.c_int()
    info = np.zeros(SPEC_MAX_REGIONS * 5, np.int32)
    n = lib.spectral_recursive(src, w, h, int(smooth), float(prom_rel), int(min_region), int(max_depth),
                               out, labels, hist, thr, ctypes.byref(n_thr), peaks, ctypes.byref(n_peaks),
                               info, SPEC_MAX_REGIONS)
    if n < 0:
        raise RuntimeError(f"spectral_recursive failed (code {n})")
    return dict(out=out, labels=labels, hist=hist, n=n,
                thr=[int(t) for t in thr[:n_thr.value]], peaks=[int(p) for p in peaks[:n_peaks.value]],
                info=info[:min(n, SPEC_MAX_REGIONS) * 5].reshape(-1, 5).copy())


def run_local_threshold(lib, gray, method, block, param, interpolate, min_contrast):
    h, w = gray.shape
    src = np.ascontiguousarray(gray)
    out = np.empty((h, w), np.uint8)
    tmap = np.empty((h, w), np.uint8)
    rc = lib.local_threshold(src, w, h, method, int(block), float(param),
                             int(interpolate), int(min_contrast), out, tmap)
    if rc < 0:
        raise RuntimeError(f"local_threshold failed (code {rc})")
    return out, tmap


AGG_MAXM = 1500


def run_agglomerative(lib, img, levels, linkage, k, dist_thr):
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else 3
    src = np.ascontiguousarray(img)
    out = np.empty_like(src)
    labels = np.empty((h, w), np.int32)
    centers = np.zeros(AGG_MAXM * ch, np.float32)
    counts = np.zeros(AGG_MAXM, np.int32)
    heights = np.zeros(AGG_MAXM, np.float64)
    info = np.zeros(4, np.int32)
    n = lib.agglomerative_segment(src, w, h, ch, int(levels), int(linkage), int(k), float(dist_thr),
                                  out, labels, centers, counts, heights, info)
    if n < 0:
        raise RuntimeError(f"agglomerative_segment failed (code {n})")
    return out, labels, centers[:n * ch].reshape(n, ch), counts[:n], heights[:info[3]].copy(), info


def resize_to_max_side(lib, img, max_side):
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    f = max_side / s
    nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
    ch = 1 if img.ndim == 2 else 3
    dst = np.empty((nh, nw) if ch == 1 else (nh, nw, 3), np.uint8)
    lib.resize_area(np.ascontiguousarray(img), w, h, ch, dst, nw, nh)
    return dst


def run_mean_shift(lib, img, hs, hr, kernel, max_iter, eps, merge_frac, min_size):
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else 3
    src = np.ascontiguousarray(img)
    filtered = np.empty_like(src)
    out = np.empty_like(src)
    labels = np.empty((h, w), np.int32)
    stats = np.zeros(2, np.float64)
    n = lib.mean_shift_segment(src, w, h, ch, float(hs), float(hr), int(kernel), int(max_iter),
                               float(eps), float(merge_frac), int(min_size),
                               filtered, out, labels, stats)
    if n < 0:
        raise RuntimeError(f"mean_shift_segment failed (code {n})")
    return filtered, out, labels, n, stats[0]


PALETTE = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40],
                    [148, 103, 189], [140, 86, 75], [227, 119, 194], [188, 189, 34],
                    [23, 190, 207], [127, 127, 127]], np.uint8)


def colorize_labels(labels):
    """Display only: one flat colour per class index."""
    return PALETTE[labels.astype(np.int64) % len(PALETTE)]


def boundaries_overlay(img, labels):
    """Display only: red lines where the region label changes."""
    rgb = np.stack([img] * 3, axis=-1) if img.ndim == 2 else img.copy()
    edge = np.zeros(labels.shape, bool)
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
    rgb[edge] = (255, 0, 0)
    return rgb


def auto_seeds(lib, img, mode, n, gap):
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else 3
    src = np.ascontiguousarray(img)
    buf = np.zeros(2 * n, np.int32)
    if mode == "Brightest pixel(s)":
        found = lib.brightest_seeds(src, w, h, ch, n, gap, buf)
    else:
        found = lib.histogram_peak_seeds(src, w, h, ch, n, gap, buf)
    return [(int(buf[2 * i]), int(buf[2 * i + 1])) for i in range(found)]


def parse_seeds(text, w, h):
    seeds = []
    for part in text.replace("\n", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        x, y = [int(v) for v in part.replace(" ", "").split(",")]
        if 0 <= x < w and 0 <= y < h:
            seeds.append((x, y))
    return seeds


def mark_seeds(img, seeds, r=3):
    """Draw small red squares on a copy of the image (display only)."""
    rgb = np.stack([img] * 3, axis=-1) if img.ndim == 2 else img.copy()
    h, w = rgb.shape[:2]
    for x, y in seeds:
        rgb[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)] = (255, 0, 0)
    return rgb


def show(target, image, caption):
    """st.image that works on old and new Streamlit versions."""
    try:
        target.image(image, caption=caption, width="stretch")
    except Exception:
        target.image(image, caption=caption, use_container_width=True)


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def _show_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except Exception:
        st.altair_chart(chart, use_container_width=True)


WHITE_RULE = "Pixels >= T are white (T = first white gray level, lecture slide 5)."


def _line_pos(T):
    """x position of a threshold line: T = 256 ("nothing is white") is drawn at 255."""
    return min(int(T), 255)


def _plot_histogram(hist, T, log_scale):
    """Large 256-bin histogram with labelled axes and the threshold as a red line.
    The label always shows the real T; only the line is clamped to the axis."""
    import altair as alt
    import pandas as pd
    df = pd.DataFrame({"gray": np.arange(256), "count": hist.astype(np.int64)})
    ticks = list(range(0, 256, 16)) + [255]
    base = alt.Chart(df).mark_area(
        interpolate="step-after", opacity=0.75, color="#4c78a8",
        line={"color": "#1f4e79", "strokeWidth": 1.5}
    ).encode(
        x=alt.X("gray:Q", title="Gray level (0 = black, 255 = white)",
                scale=alt.Scale(domain=[0, 255], nice=False),
                axis=alt.Axis(values=ticks, labelFontSize=13, titleFontSize=15)),
        y=alt.Y("count:Q", title="Pixel count",
                scale=alt.Scale(type="symlog" if log_scale else "linear"),
                axis=alt.Axis(labelFontSize=13, titleFontSize=15)),
        tooltip=[alt.Tooltip("gray:Q", title="Gray level"),
                 alt.Tooltip("count:Q", title="Pixels")])
    tdf = pd.DataFrame({"T": [_line_pos(T)]})
    rule = alt.Chart(tdf).mark_rule(color="red", strokeWidth=3).encode(x="T:Q")
    label = alt.Chart(tdf).mark_text(align="right" if T > 255 else "left", dx=-8 if T > 255 else 8,
                                     dy=10, color="red", fontSize=16, fontWeight="bold"
                                     ).encode(x="T:Q", y=alt.value(0), text=alt.value(f"T = {T}"))
    _show_chart((base + rule + label).properties(height=450, title="Gray-level histogram"))
    st.caption(WHITE_RULE + (" T = 256: no gray level reaches T, so no pixel is white."
                             if T > 255 else ""))


def _plot_curve(curve, T, y_title, title):
    """Criterion curve versus threshold, with the chosen T marked.
    curve[T] is the criterion of the split "gray < T | gray >= T"."""
    import altair as alt
    import pandas as pd
    df = pd.DataFrame({"T": np.arange(256), "v": curve}).dropna()
    line = alt.Chart(df).mark_line(color="#2ca02c", strokeWidth=2.5).encode(
        x=alt.X("T:Q", title="Threshold T (gray level)",
                scale=alt.Scale(domain=[0, 255], nice=False),
                axis=alt.Axis(values=list(range(0, 256, 16)) + [255],
                              labelFontSize=13, titleFontSize=15)),
        y=alt.Y("v:Q", title=y_title, scale=alt.Scale(zero=False),
                axis=alt.Axis(labelFontSize=13, titleFontSize=15)),
        tooltip=[alt.Tooltip("T:Q", title="T"), alt.Tooltip("v:Q", title=y_title)])
    rule = alt.Chart(pd.DataFrame({"T": [_line_pos(T)]})).mark_rule(color="red", strokeWidth=3).encode(x="T:Q")
    _show_chart((line + rule).properties(height=400, title=title))


def _plot_histogram_multi(hist, thresholds, peaks, log_scale, means=None):
    """Spectral histogram: every class has its own colour (same colours as the 'Classes (colors)'
    image), red-black lines = thresholds, triangles = detected modes, legend = class ranges."""
    import altair as alt
    import pandas as pd
    n = len(thresholds) + 1
    edges = [0] + list(thresholds) + [256]       # T_k = first gray level of class k
    hexes = ["#%02x%02x%02x" % tuple(int(v) for v in PALETTE[i % len(PALETTE)]) for i in range(n)]
    names = []
    for i in range(n):
        extra = f"  (mean {means[i]:.0f})" if means is not None and i < len(means) else ""
        names.append(f"Class {i}:  {edges[i]} - {edges[i + 1] - 1}{extra}")
    cls = np.zeros(256, dtype=int)
    for t in thresholds:
        cls += (np.arange(256) >= t)
    df = pd.DataFrame({"gray": np.arange(256), "gray2": np.arange(1, 257),
                       "count": hist.astype(np.int64), "class": [names[c] for c in cls]})
    height = 420
    # a huge single bin (e.g. the black background at gray 0) would flatten everything else:
    # cut the axis just above the second-tallest bin and say how tall the cut bin really is
    counts = hist.astype(np.int64)
    order = np.argsort(counts)[::-1]
    clipped = None
    y_domain = None
    if not log_scale and len(order) > 1 and counts[order[0]] > 3 * max(counts[order[1]], 1):
        y_domain = [0, float(counts[order[1]]) * 1.25]
        clipped = int(order[0])
    ticks = list(range(0, 256, 32)) + [255]
    bars = alt.Chart(df).mark_bar(opacity=0.9, clip=True, orient="vertical").encode(
        x=alt.X("gray:Q", title="Gray level (0 = black, 255 = white)",
                scale=alt.Scale(domain=[0, 256], nice=False),
                axis=alt.Axis(values=ticks, labelFontSize=13, titleFontSize=15, grid=False)),
        x2="gray2:Q",
        y=alt.Y("count:Q", title="Pixel count" + (" (log scale)" if log_scale else ""),
                scale=(alt.Scale(type="symlog") if log_scale
                       else alt.Scale(domain=y_domain, nice=False, zero=True) if y_domain
                       else alt.Scale(zero=True)),
                axis=alt.Axis(labelFontSize=13, titleFontSize=15)),
        color=alt.Color("class:N", scale=alt.Scale(domain=names, range=hexes),
                        legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=500,
                                          labelFontSize=14, symbolSize=250, symbolType="square")),
        tooltip=[alt.Tooltip("gray:Q", title="Gray level"), alt.Tooltip("count:Q", title="Pixels"),
                 alt.Tooltip("class:N", title="Class")])
    layers = bars
    if thresholds:
        # bars span [gray, gray + 1) on a 0..256 axis, so x = T_k is exactly the class boundary
        # (T_k = first gray level of the class above; T = 256 is the right edge, no clamping)
        tdf = pd.DataFrame({"T": list(thresholds),
                            "label": [f"T{i + 1} = {t}" for i, t in enumerate(thresholds)],
                            "ypos": [4 + 22 * (i % 2) for i in range(len(thresholds))]})
        layers = layers + alt.Chart(tdf).mark_rule(color="#111111", strokeWidth=3, strokeDash=[7, 4]
                                                   ).encode(x="T:Q")
        layers = layers + alt.Chart(tdf).mark_text(
            align="left", dx=6, dy=2, baseline="top", color="#111111", fontSize=15, fontWeight="bold"
        ).encode(x="T:Q", y=alt.Y("ypos:Q", scale=None), text="label:N")
    if peaks:
        pdf = pd.DataFrame({"P": [p + 0.5 for p in peaks], "label": [f"mode {p}" for p in peaks]})
        layers = layers + alt.Chart(pdf).mark_point(
            shape="triangle-up", size=260, filled=True, color="#111111", stroke="white", strokeWidth=1.5
        ).encode(x="P:Q", y=alt.value(height - 12), tooltip=["label:N"])
    if clipped is not None:
        cdf = pd.DataFrame({"x": [clipped + 0.5],
                            "label": [f"gray {clipped} = {int(counts[clipped]):,} px (bar cut)"]})
        layers = layers + alt.Chart(cdf).mark_text(
            align="left", dx=10, dy=0, baseline="top", color="#555555", fontSize=12, fontStyle="italic"
        ).encode(x="x:Q", y=alt.value(34), text="label:N")
    title = alt.TitleParams("Gray-level histogram and the class of every gray level",
                            subtitle=["dashed lines = thresholds T1, T2, ...  (class = number of "
                                      "thresholds <= the gray level)"
                                      + ("   |   triangles = detected modes" if peaks else "")],
                            fontSize=18, subtitleFontSize=13)
    _show_chart(layers.properties(height=height, title=title))
    if thresholds:
        st.caption("Each T_k is the first gray level of the class above it: v >= T_k goes up "
                   "(lecture slide 5 rule).")


def has_inversion(heights, rel_tol=1e-9):
    """True if some merge happened at a smaller height than the previous merge.
    (rel_tol ignores floating-point noise of the Lance-Williams updates.)"""
    h = np.asarray(heights, dtype=np.float64)
    if len(h) < 2:
        return False
    tol = rel_tol * np.maximum(1.0, np.abs(h[:-1]))
    return bool(np.any(h[1:] < h[:-1] - tol))


def _plot_merge_heights(heights, m_init, n_final):
    """Merge height vs. number of clusters left (the top of the dendrogram).
    The heights are NOT assumed to increase (centroid linkage can have inversions)."""
    import altair as alt
    import pandas as pd
    left = m_init - 1 - np.arange(len(heights))
    df = pd.DataFrame({"clusters": left, "height": heights})
    df = df[df["clusters"] <= 40]
    if df.empty:
        return
    line = alt.Chart(df).mark_line(point=True, color="#2ca02c", strokeWidth=2.5).encode(
        x=alt.X("clusters:Q", title="Clusters left after the merge",
                axis=alt.Axis(labelFontSize=13, titleFontSize=15)),
        y=alt.Y("height:Q", title="Merge distance", scale=alt.Scale(zero=False),
                axis=alt.Axis(labelFontSize=13, titleFontSize=15)),
        tooltip=["clusters", "height"])
    rule = alt.Chart(pd.DataFrame({"n": [n_final]})).mark_rule(color="red", strokeWidth=3).encode(x="n:Q")
    _show_chart((line + rule).properties(height=350, title="Dendrogram top: merge distance (red = chosen cut)"))
    if has_inversion(heights):
        st.caption("Centroid linkage can merge at a smaller distance than a previous merge "
                   "(inversion), so the curve isn't monotonic.")


# ----------------------------------------------------------------------------
# UI building blocks
#   Every method is described by two functions:
#     settings(prefix, ctx) -> dict   draws its widgets in the SIDEBAR, returns the values
#     run(lib, ctx, params) -> dict   calls the engine, returns what has to be displayed:
#         images  : [(image, caption), ...]   (the first one is the input)
#         metrics : [(label, short value), ...]
#         info    : [markdown line, ...]
#         table   : list of dict rows (or None)
#         plots   : [("hist"|"curve"|"histmulti"|"merge", args...), ...]
#         warning : text or None
#   ctx = dict(sig, gray, img, as_gray, w, h): the image is uploaded ONCE (sidebar)
#   and every method reads it from ctx.
# ----------------------------------------------------------------------------
IMG_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]


# ----------------------------------------------------------------------------
# Keeping the settings alive
#   Streamlit deletes the value of a widget that is not drawn in a run. That happens
#   when the image is swapped (there is a run with an empty uploader, where main()
#   stops before the settings), when "Compare" is switched off (slot B is not drawn)
#   and when a slot's method changes (the old method's widgets are not drawn).
#   New Streamlit: persist_state="page" keeps the value of a hidden widget.
#   Old Streamlit: re-assign the settings keys at the top of every run (documented
#   trick: the value then belongs to the script, not to the widget, and survives).
# ----------------------------------------------------------------------------
def _supports_persist_state():
    import inspect
    try:
        return "persist_state" in inspect.signature(st.slider).parameters
    except (TypeError, ValueError):
        return False


KEEP = {"persist_state": "page"} if _supports_persist_state() else {}


def _is_settings_key(k):
    """Keys of the sidebar settings widgets (not the uploader, the Run button or results)."""
    return k in ("img_mode", "compare") or k.startswith(("a_", "b_"))


def keep_settings_alive():
    if KEEP:
        return                  # widgets keep their own state (persist_state)
    for k in list(st.session_state.keys()):
        if _is_settings_key(k):
            st.session_state[k] = st.session_state[k]


def _sig(up):
    """Identify the uploaded file, so results of an old image are never shown for a new one."""
    return (up.name, up.size)


def show_grid(items, per_row):
    for i in range(0, len(items), per_row):
        row = items[i:i + per_row]
        cols = st.columns(per_row)
        for c, (img, cap) in zip(cols, row):
            show(c, img, cap)


def render_plot(spec):
    kind, args = spec[0], spec[1:]
    if kind == "hist":
        _plot_histogram(*args)
    elif kind == "curve":
        _plot_curve(*args)
    elif kind == "histmulti":
        _plot_histogram_multi(*args)
    elif kind == "merge":
        _plot_merge_heights(*args)


def display_result(res, compact):
    """compact=True when two results are shown side by side (2 images per row)."""
    if res.get("warning"):
        st.warning(res["warning"])
    imgs = res["images"]
    show_grid(imgs, 2 if compact else min(4, len(imgs)))
    for line in res.get("info") or []:
        st.write(line)
    if res.get("metrics"):
        cols = st.columns(len(res["metrics"]))
        for c, (label, value) in zip(cols, res["metrics"]):
            c.metric(label, value)
    if res.get("table"):
        st.dataframe(res["table"])
    for spec in res.get("plots") or []:
        render_plot(spec)


# ----------------------------------------------------------------------------
# K-Means
# ----------------------------------------------------------------------------
def kmeans_settings(p, ctx):
    k = st.slider("K (clusters)", 2, 16, 4, key=p + "k", **KEEP)
    init = st.selectbox("Initialization", ["Random", "K-Means++"], key=p + "init", **KEEP)
    restarts = st.slider("Restarts", 1, 10, 3, key=p + "rs", **KEEP)
    max_iter = st.slider("Max iterations", 5, 300, 100, key=p + "it", **KEEP)
    seed = st.number_input("Random seed", 0, 2**31 - 1, 42, key=p + "seed", **KEEP)
    return dict(k=k, init=init, restarts=restarts, max_iter=max_iter, seed=int(seed))


def kmeans_run(lib, ctx, prm):
    img, w, h, k = ctx["img"], ctx["w"], ctx["h"], prm["k"]
    out, labels, centers, sse, iters = run_kmeans(
        lib, img, k, 1 if prm["init"] == "K-Means++" else 0,
        prm["max_iter"], prm["restarts"], prm["seed"])
    counts = np.bincount(labels.reshape(-1), minlength=k)
    rows = [{"cluster": j, "center": ", ".join(f"{v:.1f}" for v in centers[j]),
             "pixels": int(counts[j]), "share %": round(100.0 * counts[j] / (w * h), 2)}
            for j in range(k)]
    return dict(images=[(img, "Input"), (out, f"K-Means (K={k})")],
                metrics=[("SSE", f"{sse:,.0f}"), ("Iterations", iters)], table=rows)


# ----------------------------------------------------------------------------
# Region Growing
# ----------------------------------------------------------------------------
def rg_settings(p, ctx):
    img, w, h = ctx["img"], ctx["w"], ctx["h"]
    seed_mode = st.radio("Seed selection", ["Manual (x, y)", "Brightest pixel(s)", "Histogram peaks"],
                         key=p + "sm", **KEEP)
    if seed_mode == "Manual (x, y)":
        txt = st.text_area("Seeds: one 'x,y' per line or separated by ';'", f"{w // 2},{h // 2}",
                           key=p + f"txt{w}x{h}", **KEEP)
        try:
            seeds = parse_seeds(txt, w, h) if txt.strip() else []
        except ValueError:
            seeds = []
            st.warning("Could not read the seeds. Use the format x,y")
    else:
        n = st.slider("Number of seeds", 1, 8, 2, key=p + "n", **KEEP)
        gap = st.slider("Min spacing (pixels)" if seed_mode == "Brightest pixel(s)"
                        else "Min gray-level gap between peaks", 1, 100, 20, key=p + "gap", **KEEP)
        seeds = auto_seeds(lib_ref(), img, seed_mode, n, gap)
    thr_max = 255.0 if ctx["as_gray"] else 441.0
    thr = st.slider("Threshold (distance to region mean)", 1.0, thr_max, 25.0,
                    key=p + ("thg" if ctx["as_gray"] else "thc"), **KEEP)
    st.caption("Seeds: " + (", ".join(f"({x},{y})" for x, y in seeds) if seeds else "none"))
    return dict(seeds=seeds, thr=thr)


def rg_run(lib, ctx, prm):
    img, w, h, seeds = ctx["img"], ctx["w"], ctx["h"], prm["seeds"]
    if not seeds:
        raise RuntimeError("Region Growing needs at least one valid seed inside the image.")
    out, labels, assigned = run_region_grow(lib, img, seeds, prm["thr"])
    counts = np.bincount(labels.reshape(-1), minlength=len(seeds) + 1)
    rows = [{"region": i + 1, "seed": f"({seeds[i][0]},{seeds[i][1]})", "pixels": int(counts[i + 1])}
            for i in range(len(seeds))]
    return dict(images=[(img, "Input"), (mark_seeds(img, seeds), "Seeds (red)"),
                        (out, "Grown regions (black = not reached)")],
                metrics=[("Pixels assigned", f"{assigned:,}"),
                         ("Coverage", f"{100.0 * assigned / (w * h):.1f}%")],
                table=rows)


# ----------------------------------------------------------------------------
# Otsu / Optimal (global thresholding)
# ----------------------------------------------------------------------------
def thr_settings(p, ctx):
    invert = st.checkbox("Invert result", False, key=p + "inv", **KEEP)
    log = st.checkbox("Log scale for histogram counts", False, key=p + "log", **KEEP)
    return dict(invert=invert, log=log)


def make_thr_run(method, label, curve_ylabel, curve_title):
    def run(lib, ctx, prm):
        gray = ctx["gray"]
        out, T, hist, curve = run_global_threshold(lib, gray, method)
        if prm["invert"]:
            out = 255 - out
        plots = [("hist", hist, T, prm["log"])]
        if not np.all(np.isnan(curve)):          # the iterative method has no curve
            plots.append(("curve", curve, T, curve_ylabel, curve_title))
        return dict(images=[(gray, "Input (gray)"), (out, label)],
                    metrics=[("Threshold T", T),
                             ("White pixels", f"{100.0 * (out == 255).mean():.1f}%")],
                    plots=plots)
    return run


# ----------------------------------------------------------------------------
# Spectral (multi-level) thresholding
# ----------------------------------------------------------------------------
SPECTRAL_ALGS = {
    "Recursive (Sonka, lecture slide 18)": 2,
    "Multi-Otsu (max between-class variance)": 0,
    "Histogram modes (K most prominent peaks)": 1,
}


def spectral_settings(p, ctx):
    alg = st.selectbox("Algorithm", list(SPECTRAL_ALGS.keys()), key=p + "alg", **KEEP)
    method = SPECTRAL_ALGS[alg]
    n, smooth, prom, conn, min_region, depth = 3, 5, 5, False, 64, 6
    if method in (0, 1):
        n = st.slider("Number of classes K", 3, 8, 3, key=p + "n", **KEEP)
    else:
        conn = st.checkbox("Split into connected regions (lecture reading)", True, key=p + "conn", **KEEP)
        st.caption("No K: every region is split until its histogram has one significant peak"
                   + (" (each connected region gets its own thresholds)." if conn
                      else " (regions = gray-level intervals, one global set of thresholds)."))
    if method in (1, 2):
        smooth = st.slider("Histogram smoothing radius", 0, 20, 5, key=p + "sm", **KEEP)
        prom = st.slider("Min peak prominence (% of the tallest peak)", 1, 50, 5, step=1,
                         key=p + "prom", **KEEP)
    if method == 2 and conn:
        min_region = st.slider("Min region size (pixels)", 8, 1000, 64, key=p + "minreg", **KEEP)
        depth = st.slider("Max depth (splitting levels)", 1, 10, 6, key=p + "depth", **KEEP)
    log = st.checkbox("Log scale for histogram counts", False, key=p + "log", **KEEP)
    return dict(method=method, n=n, smooth=smooth, prom=prom, conn=conn, min_region=min_region,
                depth=depth, log=log)


def spectral_connected_run(lib, ctx, prm):
    gray, w, h = ctx["gray"], ctx["w"], ctx["h"]
    r = run_spectral_recursive(lib, gray, prm["smooth"], prm["prom"] / 100.0,
                               prm["min_region"], prm["depth"])
    n, info = r["n"], r["info"]
    big = info[np.argsort(-info[:, 3], kind="stable")[:50]]          # largest 50 regions
    rows = [{"region": int(i), "gray range": f"{mn} - {mx}", "mean gray": round(m10 / 10.0, 1),
             "pixels": int(c), "share %": round(100.0 * c / (w * h), 2)} for i, mn, mx, c, m10 in big]
    small = int(np.sum(info[:, 3] < prm["min_region"]))
    lines = ["**Thresholds of the first split (whole image):** "
             + (", ".join(str(t) for t in r["thr"]) if r["thr"] else "none")
             + " ; deeper regions get their own thresholds."]
    if n > len(rows):
        lines.append(f"Table: the {len(rows)} largest of {n} regions"
                     + (f" ({small} regions are smaller than {prm['min_region']} px)" if small else "") + ".")
    warn = None
    if n == 1:
        warn = ("No region has two significant peaks, so nothing was split. "
                "Lower the min peak prominence (%) or the smoothing radius.")
    return dict(images=[(gray, "Input (gray)"), (r["out"], f"{n} regions (mean gray)"),
                        (colorize_labels(r["labels"]), "Regions (colors)"),
                        (boundaries_overlay(r["out"], r["labels"]), "Region boundaries (red)")],
                info=lines, metrics=[("Regions found", f"{n:,}")], table=rows, warning=warn,
                plots=[("histmulti", r["hist"], r["thr"], r["peaks"], prm["log"])])


def spectral_run(lib, ctx, prm):
    if prm["method"] == 2 and prm["conn"]:
        return spectral_connected_run(lib, ctx, prm)
    gray, w, h = ctx["gray"], ctx["w"], ctx["h"]
    r = run_spectral(lib, gray, prm["method"], prm["n"], prm["smooth"], prm["prom"] / 100.0)
    thr = r["thr"]
    classes = len(thr) + 1
    counts = np.bincount(r["labels"].reshape(-1), minlength=classes)
    edges = [0] + thr + [256]           # T_k = first gray level of class k (v >= T_k)
    rows = [{"class": i, "gray range": f"{edges[i]} - {edges[i + 1] - 1}",
             "mean gray": round(float(r["means"][i]), 1), "pixels": int(counts[i]),
             "share %": round(100.0 * counts[i] / (w * h), 2)} for i in range(classes)]
    warn = None
    if prm["method"] == 2:
        if classes == 1:
            warn = ("No region has two significant peaks, so nothing was split. "
                    "Lower the min peak prominence (%) or the smoothing radius.")
    elif classes < prm["n"]:
        warn = (f"Only {classes} class(es) could be found (asked for {prm['n']}): the histogram has "
                "fewer significant modes. Lower the min peak prominence (%) or the smoothing radius, "
                "or use Multi-Otsu.")
    return dict(images=[(gray, "Input (gray)"),
                        (r["out"], f"{classes} classes (evenly spaced grays)"),
                        (colorize_labels(r["labels"]), "Classes (colors)")],
                info=["**Thresholds** (first gray level of the next class): "
                      + (", ".join(str(t) for t in thr) if thr else "none")],
                metrics=[("Separability \u03c3\u00b2_B / \u03c3\u00b2_T", f"{r['sep']:.3f}")],
                table=rows, warning=warn,
                plots=[("histmulti", r["hist"], thr, r["peaks"], prm["log"], r["means"])])


# ----------------------------------------------------------------------------
# Local thresholding
# ----------------------------------------------------------------------------
LOCAL_METHODS = {
    "Block-wise Otsu (m x m sub-images)": 0,
    "Block-wise iterative optimal (m x m sub-images)": 1,
    "Adaptive mean (sliding window)": 2,
    "Sauvola (sliding window)": 3,
}


def local_settings(p, ctx):
    label = st.selectbox("Algorithm", list(LOCAL_METHODS.keys()), key=p + "alg", **KEEP)
    method = LOCAL_METHODS[label]
    interpolate, min_contrast, param = False, 0, 0.0
    if method <= 1:
        block = st.slider("Block size m (pixels)", 8, 256, 64, key=p + "block", **KEEP)
        min_contrast = st.slider("Min block contrast (max - min); below it the global T is used",
                                 0, 60, 15, key=p + "minc", **KEEP)
        interpolate = st.checkbox("Bilinear interpolation of block thresholds", False, key=p + "interp", **KEEP)
    else:
        block = st.slider("Window size (pixels, odd)", 3, 255, 31, step=2, key=p + "win", **KEEP)
        if method == 2:
            param = st.slider("C  (T = local mean - C)", -30.0, 60.0, 10.0, key=p + "c", **KEEP)
        else:
            param = st.slider("k  (T = m (1 + k (s/128 - 1)))", 0.05, 1.0, 0.34, step=0.01, key=p + "k", **KEEP)
    invert = st.checkbox("Invert result", False, key=p + "inv", **KEEP)
    return dict(label=label, method=method, block=block, param=param,
                interpolate=interpolate, min_contrast=min_contrast, invert=invert)


def local_run(lib, ctx, prm):
    gray = ctx["gray"]
    out, tmap = run_local_threshold(lib, gray, prm["method"], prm["block"], prm["param"],
                                    prm["interpolate"], prm["min_contrast"])
    gout, gT, _, _ = run_global_threshold(lib, gray, M_OTSU)
    if prm["invert"]:
        out, gout = 255 - out, 255 - gout
    return dict(images=[(gray, "Input (gray)"), (gout, f"Global Otsu (T = {gT})"),
                        (out, prm["label"]), (tmap, "Threshold T per pixel (pixel >= T -> white)")],
                metrics=[("White (global)", f"{100.0 * (gout == 255).mean():.1f}%"),
                         ("White (local)", f"{100.0 * (out == 255).mean():.1f}%")])


# ----------------------------------------------------------------------------
# Agglomerative clustering
# ----------------------------------------------------------------------------
AGG_LINKAGES = {"Average": 2, "Ward (least increase in variance)": 3,
                "Complete (max distance)": 1, "Single (min distance)": 0,
                "Centroid (distance between means)": 4}          # first entry = default


def agg_settings(p, ctx):
    link = st.selectbox("Linkage (cluster distance)", list(AGG_LINKAGES.keys()), key=p + "link", **KEEP)
    stop = st.radio("Stop merging at", ["Number of clusters K", "Merge-distance threshold"], key=p + "stop", **KEEP)
    if stop.startswith("Number"):
        k = st.slider("K (clusters)", 2, 16, 4, key=p + "k", **KEEP)
        dist_thr = 0.0
    else:
        k = 1
        dist_thr = st.slider("Stop when the next merge distance exceeds", 1.0, 300.0, 30.0, key=p + "thr", **KEEP)
    if ctx["as_gray"]:
        levels = st.slider("Histogram bins = initial clusters", 16, 256, 256, key=p + "lvg", **KEEP)
    else:
        levels = st.slider("Histogram bins per channel (initial clusters)", 4, 32, 16, key=p + "lvc", **KEEP)
    st.caption("Initial clusters = occupied cells of the colour histogram (max 1500), "
               "since N x N pixel distances are not feasible.")
    return dict(link=link, k=k, dist_thr=dist_thr, levels=levels)


def agg_run(lib, ctx, prm):
    img, w, h = ctx["img"], ctx["w"], ctx["h"]
    out, labels, centers, counts, heights, info = run_agglomerative(
        lib, img, prm["levels"], AGG_LINKAGES[prm["link"]], prm["k"], prm["dist_thr"])
    n = len(counts)
    rows = [{"cluster": j, "center": ", ".join(f"{v:.1f}" for v in centers[j]),
             "pixels": int(counts[j]), "share %": round(100.0 * counts[j] / (w * h), 2)}
            for j in range(n)]
    plots = [("merge", heights, int(info[0]), n)] if len(heights) else []
    return dict(images=[(img, "Input"), (out, f"Agglomerative ({prm['link'].split(' (')[0]}, {n} clusters)")],
                info=[f"**Initial clusters:** {int(info[0])} ({int(info[1])} bins)  |  "
                      f"**Merges:** {int(info[3])}  |  **Final clusters:** {n}"],
                table=rows, plots=plots)


# ----------------------------------------------------------------------------
# Mean shift
# ----------------------------------------------------------------------------
def ms_settings(p, ctx):
    max_side = st.slider("Max image side (pixels, speed)", 64, 512, 160, step=16, key=p + "side", **KEEP)
    hs = st.slider("Spatial bandwidth hs (pixels)", 2, 30, 8, key=p + "hs", **KEEP)
    hr = st.slider("Range bandwidth hr (color distance)", 5.0, 100.0, 25.0, key=p + "hr", **KEEP)
    kernel = st.selectbox("Kernel", ["Flat (uniform)", "Gaussian-weighted"], key=p + "kernel", **KEEP)
    max_iter = st.slider("Max iterations", 5, 50, 20, key=p + "iter", **KEEP)
    eps = st.slider("Convergence eps", 0.05, 2.0, 0.5, step=0.05, key=p + "eps", **KEEP)
    merge_frac = st.slider("Fuse regions closer than hr x", 0.1, 1.0, 0.5, step=0.05, key=p + "merge", **KEEP)
    min_size = st.slider("Min region size (pixels)", 0, 300, 20, key=p + "min", **KEEP)
    f = min(1.0, max_side / max(ctx["w"], ctx["h"]))
    npx = int(round(ctx["w"] * f)) * int(round(ctx["h"] * f))
    st.caption(f"Works on a {int(round(ctx['w'] * f))} x {int(round(ctx['h'] * f))} px copy; "
               f"~{npx * 3.14 * hs * hs * 8 / 1e6:.0f} M window operations (8 iterations assumed).")
    return dict(max_side=max_side, hs=hs, hr=hr, kernel=kernel, max_iter=max_iter, eps=eps,
                merge_frac=merge_frac, min_size=min_size)


def ms_run(lib, ctx, prm):
    small = resize_to_max_side(lib, ctx["img"], prm["max_side"])
    filt, out, labels, n, avg_it = run_mean_shift(
        lib, small, prm["hs"], prm["hr"], 1 if prm["kernel"].startswith("Gauss") else 0,
        prm["max_iter"], prm["eps"], prm["merge_frac"], prm["min_size"])
    return dict(images=[(small, "Input (resized)"), (filt, "After mean-shift filtering"),
                        (out, f"Segmentation ({n} regions)"),
                        (boundaries_overlay(out, labels), "Region boundaries (red)")],
                info=[f"**Regions:** {n}  |  **Average iterations per pixel:** {avg_it:.1f}"])


# ----------------------------------------------------------------------------
# Method registry:  name -> (id, settings, run)
# ----------------------------------------------------------------------------
METHODS = {
    "K-Means": ("km", kmeans_settings, kmeans_run),
    "Region Growing": ("rg", rg_settings, rg_run),
    "Otsu": ("otsu", thr_settings, make_thr_run(
        M_OTSU, "Otsu (max between-class variance)",
        "Between-class variance \u03c3\u00b2_B(T)",
        "Between-class variance (global, as a function of T)")),
    "Optimal Thresholding (iterative)": ("opt", thr_settings, make_thr_run(
        M_ITERATIVE, "Iterative Optimal Thresholding", "", "")),
    "Spectral Thresholding (multi-level)": ("spec", spectral_settings, spectral_run),
    "Local Thresholding": ("loc", local_settings, local_run),
    "Agglomerative": ("agg", agg_settings, agg_run),
    "Mean Shift": ("ms", ms_settings, ms_run),
}
_LIB = {}


def lib_ref():
    """The loaded engine (settings() functions that need it, e.g. automatic seeds)."""
    return _LIB["lib"]


# ----------------------------------------------------------------------------
# Main: sidebar = image (uploaded once) + method(s) + settings, main area = results
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Project 4 - Segmentation", layout="wide",
                       initial_sidebar_state="expanded")
    st.title("Project 4 - Unsupervised Segmentation")

    lib = load_engine()
    if lib is None:
        st.error("engine.dll not found next to app.py. Compile engine.cpp first:\n\n"
                 "`g++ -O2 -shared -static -o engine.dll engine.cpp`")
        st.stop()
    _LIB["lib"] = lib
    keep_settings_alive()

    with st.sidebar:
        st.header("1. Image")
        up = st.file_uploader("Upload once (gray / color)", type=IMG_TYPES, key="main_upload")
    if up is None:
        st.info("Upload an image from the sidebar to start.")
        return

    sig = _sig(up)
    rgb = np.array(Image.open(up).convert("RGB"), dtype=np.uint8)
    gray = to_gray(lib, rgb)
    h, w = gray.shape

    names = list(METHODS.keys())
    with st.sidebar:
        st.caption(f"{w} x {h} px")
        as_gray = st.radio("Treat image as", ["Color (RGB)", "Grayscale"], horizontal=True,
                           key="img_mode", **KEEP) == "Grayscale"
        st.caption("Thresholding methods always work on the grayscale image.")
        st.divider()

        st.header("2. Method & settings")
        compare = st.checkbox("Compare two methods side by side", False, key="compare", **KEEP)
        slots = ["a", "b"] if compare else ["a"]
        ctx = dict(sig=sig, gray=gray, img=gray if as_gray else rgb, as_gray=as_gray, w=w, h=h)

        chosen = {}
        for slot in slots:
            title = {"a": "Method A", "b": "Method B"}[slot] if compare else "Method"
            box = st.expander(title, expanded=True) if compare else st.container()
            with box:
                default = 0 if slot == "a" else names.index("Agglomerative")
                name = st.selectbox(title, names, index=default, key=f"{slot}_method", **KEEP)
                mid, settings_fn, _ = METHODS[name]
                prm = settings_fn(f"{slot}_{mid}_", ctx)
            chosen[slot] = (name, prm)

        run = st.button("Run", type="primary", key="run_btn")

    def current_key(slot):
        name, prm = chosen[slot]
        return (sig, as_gray, name, repr(prm))

    if run:
        for slot in slots:
            name, prm = chosen[slot]
            run_fn = METHODS[name][2]
            try:
                # spinner under the Run button (last sidebar element): in the main area
                # it pushed the previous results down while computing
                with st.sidebar, st.spinner(f"Running {name}..."):
                    res = run_fn(lib, ctx, prm)
            except Exception as e:
                st.error(f"{name}: {e}")
                st.session_state.pop(f"res_{slot}", None)
                continue
            st.session_state[f"res_{slot}"] = dict(sig=sig, name=name, key=current_key(slot), res=res)

    def show_slot(slot):
        saved = st.session_state.get(f"res_{slot}")
        if not saved or saved["sig"] != sig:
            st.info("Choose the settings in the sidebar, then press Run.")
            return
        prefix = {"a": "A - ", "b": "B - "}[slot] if compare else ""
        st.subheader(prefix + saved["name"])
        # ALWAYS exactly one caption line here, only its text changes. Adding the caption
        # only when the settings changed shifted every result element below it by one
        # position, so the browser rebuilt all images / charts (the page visibly jumped
        # on the first settings change after each Run, and again on Run).
        if saved["key"] != current_key(slot):
            st.caption("Settings changed since this result was computed - press Run to update.")
        else:
            st.caption("Computed with the current settings.")
        display_result(saved["res"], compact=compare)

    if compare:
        col_a, col_b = st.columns(2)
        with col_a:
            show_slot("a")
        with col_b:
            show_slot("b")
    else:
        show_slot("a")


if __name__ == "__main__":      # `streamlit run app.py` runs the script as __main__;
    main()                      # importing app (tests) only defines the functions