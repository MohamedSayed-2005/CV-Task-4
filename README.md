# Project 4 - Image Segmentation

A Streamlit app for thresholding and unsupervised image segmentation.
All image-processing code is written from scratch in C++ (`engine.cpp`, standard library only,
no OpenCV). Python only decodes the uploaded file, hands the array to the engine through `ctypes`,
and displays the result.

## Methods

| Part | Method | Notes |
|------|--------|-------|
| a | Optimal thresholding | Iterative (Ridler-Calvard) |
| a | Otsu | Maximum between-class variance, with the variance curve |
| a | Spectral thresholding (more than 2 modes) | Multi-Otsu (exact, dynamic programming) or histogram modes (valleys between peaks), 3 to 8 classes |
| a | Local thresholding | Block-wise Otsu / iterative (m x m sub-images, optional interpolation), adaptive mean, Sauvola |
| b | K-Means | Random or K-Means++ init, restarts |
| b | Region growing | Manual seeds, brightest pixels, or histogram peaks |
| b | Agglomerative clustering | Single (minimum distance) or complete (maximum distance) linkage; stop at K or at a merge distance |
| b | Mean shift | Joint spatial-range kernel (flat or Gaussian), region fusion, minimum region size |

## Files

- `engine.cpp` - all the algorithms (compiled to `engine.dll`)
- `app.py` - Streamlit interface
- `.gitignore` - only `engine.cpp`, `app.py`, `README.md` are tracked

## Requirements

- Python 3.9+ with `streamlit`, `numpy`, `pillow` (and `altair`, `pandas`, which come with Streamlit)
- A 64-bit C++ compiler (the same bitness as your Python), e.g. MinGW-w64 `g++`

```
pip install streamlit numpy pillow
```

## Build the engine

The compiled library is not tracked, so build it after cloning.

Windows (MinGW-w64):

```
g++ -O2 -shared -static -o engine.dll engine.cpp
```

Windows (MSVC, x64 Native Tools prompt):

```
cl /O2 /EHsc /LD engine.cpp /Fe:engine.dll
```

Linux / macOS:

```
g++ -O2 -shared -fPIC -o engine.so engine.cpp
```

If you change `engine.cpp`, close Streamlit first (Windows locks a loaded DLL), delete the old
library, and rebuild. An `AttributeError: function '...' not found` means the library is older
than `app.py`.

## Run

```
streamlit run app.py
```

## Using the app

1. **Image**: upload the image once in the sidebar. Choose whether to treat it as color or grayscale
   (the thresholding methods always use grayscale).
2. **Method & settings**: pick a method in the sidebar and adjust its settings.
3. Press **Run**. The result stays on screen until you press Run again; a note appears if the
   settings changed since the last run.
4. **Compare two methods**: tick "Compare two methods side by side" to choose Method A and Method B,
   each with its own settings. Both results are shown next to each other. You can also compare the same
   method with different settings.

## Notes

- Mean shift is slow on large images, so it works on a downscaled copy (default 160 px on the long
  side, adjustable up to 512).
- Agglomerative clustering starts from the occupied cells of the colour histogram (at most 1500
  clusters) because a pixel-by-pixel distance matrix is not feasible.
- Single linkage tends to produce one huge cluster (chaining); this is expected behaviour.
