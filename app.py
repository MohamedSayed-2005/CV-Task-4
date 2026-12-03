"""
app.py -- Project 4 (part b) Streamlit frontend.
My tab : K-Means + Region Growing   (all maths is in engine.cpp -> engine.dll)
Others : placeholder tabs, teammates fill in their own render_*() function.

Compile the engine first (64-bit, same bitness as your Python):
    g++ -O2 -shared -static-libgcc -static-libstdc++ -o engine.dll engine.cpp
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
# MY TAB: K-Means + Region Growing
# ----------------------------------------------------------------------------
def render_kmeans_region_growing_tab(lib):
    st.subheader("K-Means & Region Growing")
    up = st.file_uploader("Gray / color image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                          key="kmrg_upload")
    if up is None:
        st.info("Upload an image to start.")
        return

    rgb = np.array(Image.open(up).convert("RGB"), dtype=np.uint8)
    mode = st.radio("Treat image as", ["Color (RGB)", "Grayscale"], horizontal=True, key="kmrg_mode")
    img = to_gray(lib, rgb) if mode == "Grayscale" else rgb
    h, w = img.shape[:2]
    st.caption(f"{w} x {h} px")

    tab_km, tab_rg = st.tabs(["K-Means", "Region Growing"])

    # ---------------- K-Means ----------------
    with tab_km:
        c1, c2, c3 = st.columns(3)
        k = c1.slider("K (clusters)", 2, 16, 4, key="km_k")
        init = c2.selectbox("Initialization", ["Random", "K-Means++"], key="km_init")
        restarts = c3.slider("Restarts", 1, 10, 3, key="km_restarts")
        c4, c5 = st.columns(2)
        max_iter = c4.slider("Max iterations", 5, 300, 100, key="km_iter")
        seed = c5.number_input("Random seed", 0, 2**31 - 1, 42, key="km_seed")

        if st.button("Run K-Means", key="km_run"):
            with st.spinner("Clustering..."):
                out, labels, centers, sse, iters = run_kmeans(
                    lib, img, k, 1 if init == "K-Means++" else 0, max_iter, restarts, int(seed))
            a, b = st.columns(2)
            show(a, img, "Input")
            show(b, out, f"K-Means (K={k})")
            st.write(f"**SSE:** {sse:,.1f}  |  **Iterations (best run):** {iters}")
            counts = np.bincount(labels.reshape(-1), minlength=k)
            rows = []
            for j in range(k):
                rows.append({"cluster": j,
                             "center": ", ".join(f"{v:.1f}" for v in centers[j]),
                             "pixels": int(counts[j]),
                             "share %": round(100.0 * counts[j] / (w * h), 2)})
            st.dataframe(rows)

    # ---------------- Region Growing ----------------
    with tab_rg:
        seed_mode = st.radio("Seed selection",
                             ["Manual (x, y)", "Brightest pixel(s)", "Histogram peaks"],
                             horizontal=True, key="rg_seedmode")
        if seed_mode == "Manual (x, y)":
            txt = st.text_area("Seeds: one 'x,y' per line or separated by ';'",
                               f"{w // 2},{h // 2}", key="rg_seedtxt")
            seeds = parse_seeds(txt, w, h) if txt.strip() else []
        else:
            n = st.slider("Number of seeds", 1, 8, 2, key="rg_nseeds")
            gap = st.slider("Min spacing (pixels)" if seed_mode == "Brightest pixel(s)"
                            else "Min gray-level gap between peaks", 1, 100, 20, key="rg_gap")
            seeds = auto_seeds(lib, img, seed_mode, n, gap)

        thr_max = 255.0 if mode == "Grayscale" else 441.0
        thr = st.slider("Threshold (distance to region mean)", 1.0, thr_max, 25.0, key="rg_thr")
        st.caption("Seeds: " + (", ".join(f"({x},{y})" for x, y in seeds) if seeds else "none"))

        if st.button("Run Region Growing", key="rg_run"):
            if not seeds:
                st.error("Need at least one valid seed inside the image.")
            else:
                with st.spinner("Growing regions..."):
                    out, labels, assigned = run_region_grow(lib, img, seeds, thr)
                a, b, c = st.columns(3)
                show(a, img, "Input")
                show(b, mark_seeds(img, seeds), "Seeds (red)")
                show(c, out, "Grown regions (black = not reached)")
                st.write(f"**Pixels assigned:** {assigned:,} of {w * h:,} "
                         f"({100.0 * assigned / (w * h):.1f}%)")
                counts = np.bincount(labels.reshape(-1), minlength=len(seeds) + 1)
                st.dataframe([{"region": i + 1, "seed": f"({seeds[i][0]},{seeds[i][1]})",
                               "pixels": int(counts[i + 1])} for i in range(len(seeds))])


# ----------------------------------------------------------------------------
# Teammates' tabs (placeholders -- replace the body with your own code)
# ----------------------------------------------------------------------------
def render_agglomerative_tab(lib):
    st.info("Agglomerative clustering -- teammate's part.")


def render_mean_shift_tab(lib):
    st.info("Mean shift -- teammate's part.")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Project 4 - Segmentation", layout="wide")
    st.title("Project 4 - Unsupervised Segmentation")

    lib = load_engine()
    if lib is None:
        st.error("engine.dll not found next to app.py. Compile engine.cpp first:\n\n"
                 "`g++ -O2 -shared -static-libgcc -static-libstdc++ -o engine.dll engine.cpp`")
        st.stop()

    t1, t2, t3 = st.tabs(["K-Means & Region Growing", "Agglomerative", "Mean Shift"])
    with t1:
        render_kmeans_region_growing_tab(lib)
    with t2:
        render_agglomerative_tab(lib)
    with t3:
        render_mean_shift_tab(lib)


main()
