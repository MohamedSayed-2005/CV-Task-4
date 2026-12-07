// engine.cpp  --  Project 4 (part b): K-Means + Region Growing + Otsu + Iterative Optimal thresholding
//                 + Spectral (multi-level) + Local thresholding + Agglomerative + Mean Shift
// Written from scratch. No OpenCV, no external libraries (C++ standard library only).
//
// Build (MinGW-w64, 64-bit):
//   g++ -O2 -shared -static -o engine.dll engine.cpp
// Build (MSVC, x64 Native Tools prompt):
//   cl /O2 /EHsc /LD engine.cpp /Fe:engine.dll
//
// Image layout expected from Python: row-major, interleaved, uint8
//   channels = 1 (gray)  -> img[y*w + x]
//   channels = 3 (RGB)   -> img[(y*w + x)*3 + c]

#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <limits>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using std::vector;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static inline float gray_of(const uint8_t* p, int ch) {
    if (ch == 1) return (float)p[0];
    return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
}

static inline double dist2(const float* a, const float* b, int ch) {
    double s = 0.0;
    for (int c = 0; c < ch; ++c) {
        double d = (double)a[c] - (double)b[c];
        s += d * d;
    }
    return s;
}

static inline uint8_t clamp_u8(double v) {
    if (v < 0.0) return 0;
    if (v > 255.0) return 255;
    return (uint8_t)(v + 0.5);
}

// ---------------------------------------------------------------------------
// RGB -> gray (intensity), used when the user wants to treat the image as gray
// ---------------------------------------------------------------------------
API void rgb_to_gray(const uint8_t* rgb, int w, int h, uint8_t* out) {
    long N = (long)w * h;
    for (long i = 0; i < N; ++i)
        out[i] = clamp_u8(gray_of(rgb + i * 3, 3));
}

// ---------------------------------------------------------------------------
// K-MEANS (lecture slides: "K-means clustering" + "K-Means++" + "design choices")
//   1. initialise K centers  (init_mode 0 = random pixels, 1 = K-Means++)
//   2. assign every point p to the closest center c_i
//   3. set every c_i to the mean of the points in cluster i
//   4. if any c_i changed, go back to step 2
// Objective: minimise sum of squared distances to the closest center.
// "May want to perform multiple restarts" -> `restarts`, best SSE is kept.
// Feature space: the pixel value itself (1-D intensity or 3-D RGB).
//
// Returns 0 on success, negative on bad arguments.
// ---------------------------------------------------------------------------
static void assign_all(const vector<float>& X, long N, int ch, const vector<float>& C,
    int k, vector<int>& L, double& sse) {
    sse = 0.0;
    for (long i = 0; i < N; ++i) {
        const float* p = &X[i * ch];
        double best = std::numeric_limits<double>::max();
        int bi = 0;
        for (int j = 0; j < k; ++j) {
            double d = dist2(p, &C[(size_t)j * ch], ch);
            if (d < best) { best = d; bi = j; }
        }
        L[i] = bi;
        sse += best;
    }
}

API int kmeans_segment(const uint8_t* img, int w, int h, int ch, int k,
    int init_mode, int max_iter, int restarts, unsigned seed,
    uint8_t* out, int32_t* labels, float* centers_out,
    double* sse_out, int* iters_out) {
    long N = (long)w * h;
    if (!img || !out || w <= 0 || h <= 0 || (ch != 1 && ch != 3)) return -1;
    if (k < 1 || (long)k > N) return -2;
    if (max_iter < 1) max_iter = 1;
    if (restarts < 1) restarts = 1;

    vector<float> X((size_t)N * ch);
    for (long i = 0; i < N * ch; ++i) X[i] = (float)img[i];

    std::mt19937 rng(seed);
    std::uniform_int_distribution<long> pick(0, N - 1);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    double bestSSE = std::numeric_limits<double>::max();
    vector<float> bestC;
    vector<int> bestL;
    int bestIters = 0;

    for (int r = 0; r < restarts; ++r) {
        vector<float> C((size_t)k * ch);

        // ---- Step 1: initialisation ----
        if (init_mode == 1) {
            // K-Means++: first center random, next ones with prob ~ D(p)^2
            long first = pick(rng);
            for (int c = 0; c < ch; ++c) C[c] = X[first * ch + c];
            vector<double> d2((size_t)N, std::numeric_limits<double>::max());
            for (int j = 1; j < k; ++j) {
                double total = 0.0;
                for (long i = 0; i < N; ++i) {
                    double d = dist2(&X[i * ch], &C[(size_t)(j - 1) * ch], ch);
                    if (d < d2[i]) d2[i] = d;
                    total += d2[i];
                }
                long chosen = pick(rng);
                if (total > 0.0) {
                    double target = unif(rng) * total, acc = 0.0;
                    chosen = N - 1;
                    for (long i = 0; i < N; ++i) {
                        acc += d2[i];
                        if (acc >= target) { chosen = i; break; }
                    }
                }
                for (int c = 0; c < ch; ++c) C[(size_t)j * ch + c] = X[chosen * ch + c];
            }
        }
        else {
            // random: K distinct random pixels
            vector<long> chosen;
            while ((int)chosen.size() < k) {
                long idx = pick(rng);
                if (std::find(chosen.begin(), chosen.end(), idx) == chosen.end())
                    chosen.push_back(idx);
            }
            for (int j = 0; j < k; ++j)
                for (int c = 0; c < ch; ++c) C[(size_t)j * ch + c] = X[chosen[j] * ch + c];
        }

        vector<int> L((size_t)N, 0);
        double sse = 0.0;
        int it = 0;
        for (; it < max_iter; ++it) {
            // ---- Step 2: assign points to closest center ----
            assign_all(X, N, ch, C, k, L, sse);

            // ---- Step 3: centers = mean of their points ----
            vector<double> sums((size_t)k * ch, 0.0);
            vector<long> cnt(k, 0);
            for (long i = 0; i < N; ++i) {
                int j = L[i];
                cnt[j]++;
                for (int c = 0; c < ch; ++c) sums[(size_t)j * ch + c] += X[i * ch + c];
            }
            vector<float> newC((size_t)k * ch);
            for (int j = 0; j < k; ++j) {
                if (cnt[j] == 0) {          // empty cluster: re-seed with a random pixel
                    long idx = pick(rng);
                    for (int c = 0; c < ch; ++c) newC[(size_t)j * ch + c] = X[idx * ch + c];
                }
                else {
                    for (int c = 0; c < ch; ++c)
                        newC[(size_t)j * ch + c] = (float)(sums[(size_t)j * ch + c] / cnt[j]);
                }
            }

            // ---- Step 4: did any center change? ----
            double shift = 0.0;
            for (size_t t = 0; t < C.size(); ++t)
                shift = std::max(shift, (double)std::fabs(newC[t] - C[t]));
            C.swap(newC);
            if (shift < 1e-4) { ++it; break; }
        }

        // final assignment with the final centers (labels + SSE consistent)
        assign_all(X, N, ch, C, k, L, sse);

        if (sse < bestSSE) {
            bestSSE = sse;
            bestC = C;
            bestL = L;
            bestIters = it;
        }
    }

    // output image: every pixel replaced by its cluster center
    for (long i = 0; i < N; ++i) {
        int j = bestL[i];
        if (labels) labels[i] = j;
        for (int c = 0; c < ch; ++c) out[i * ch + c] = clamp_u8(bestC[(size_t)j * ch + c]);
    }
    if (centers_out)
        for (size_t t = 0; t < bestC.size(); ++t) centers_out[t] = bestC[t];
    if (sse_out) *sse_out = bestSSE;
    if (iters_out) *iters_out = bestIters;
    return 0;
}

// ---------------------------------------------------------------------------
// REGION GROWING (lecture: seeds + homogeneity predicate)
//   - start from one or more seed pixels (all seeds grow at the same time)
//   - a neighbouring pixel joins a region if it satisfies the predicate:
//       distance(pixel value, current region mean) <= threshold
//     (average-intensity / color predicate; 1-D abs diff or RGB Euclidean)
//   - 4-connected neighbourhood
// labels: 0 = not in any region, i = grown from seed number i (1-based).
// out   : every region painted with its mean value, unassigned pixels = black.
// Returns the number of pixels that were assigned to a region (or <0 on error).
// ---------------------------------------------------------------------------
API long region_grow(const uint8_t* img, int w, int h, int ch,
    const int* seeds_xy, int n_seeds, double threshold,
    uint8_t* out, int32_t* labels) {
    long N = (long)w * h;
    if (!img || !out || !labels || w <= 0 || h <= 0 || (ch != 1 && ch != 3)) return -1;
    if (n_seeds < 1 || !seeds_xy) return -2;

    for (long i = 0; i < N; ++i) labels[i] = 0;

    vector<double> sums((size_t)n_seeds * ch, 0.0);
    vector<long> cnt(n_seeds, 0);
    vector<long> queue;
    queue.reserve((size_t)N);

    for (int s = 0; s < n_seeds; ++s) {
        int x = seeds_xy[2 * s], y = seeds_xy[2 * s + 1];
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        long idx = (long)y * w + x;
        if (labels[idx] != 0) continue;      // pixel already taken by another seed
        labels[idx] = s + 1;
        cnt[s] = 1;
        for (int c = 0; c < ch; ++c) sums[(size_t)s * ch + c] = img[idx * ch + c];
        queue.push_back(idx);
    }

    static const int dx[4] = { 1, -1, 0, 0 };
    static const int dy[4] = { 0, 0, 1, -1 };
    double thr2 = threshold * threshold;

    size_t head = 0;
    while (head < queue.size()) {
        long p = queue[head++];
        int l = labels[p] - 1;
        int px = (int)(p % w), py = (int)(p / w);
        for (int d = 0; d < 4; ++d) {
            int nx = px + dx[d], ny = py + dy[d];
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
            long q = (long)ny * w + nx;
            if (labels[q] != 0) continue;

            // predicate: distance to the current region mean
            double dd = 0.0;
            for (int c = 0; c < ch; ++c) {
                double mean = sums[(size_t)l * ch + c] / (double)cnt[l];
                double diff = (double)img[q * ch + c] - mean;
                dd += diff * diff;
            }
            if (dd <= thr2) {
                labels[q] = l + 1;
                cnt[l]++;
                for (int c = 0; c < ch; ++c) sums[(size_t)l * ch + c] += img[q * ch + c];
                queue.push_back(q);
            }
        }
    }

    long assigned = 0;
    for (long i = 0; i < N; ++i) {
        int l = labels[i];
        if (l == 0) {
            for (int c = 0; c < ch; ++c) out[i * ch + c] = 0;
        }
        else {
            ++assigned;
            for (int c = 0; c < ch; ++c)
                out[i * ch + c] = clamp_u8(sums[(size_t)(l - 1) * ch + c] / (double)cnt[l - 1]);
        }
    }
    return assigned;
}

// ---------------------------------------------------------------------------
// SEED SELECTION (lecture: "How do we choose the seed(s) in practice?")
//  1) brightest pixel(s)  (e.g. infrared targets)
//  2) without prior knowledge: histogram -> gray levels of the strongest peaks
// Both write (x,y) pairs into out_xy and return how many seeds were found.
// ---------------------------------------------------------------------------
API int brightest_seeds(const uint8_t* img, int w, int h, int ch, int n,
    int min_dist, int* out_xy) {
    long N = (long)w * h;
    if (!img || !out_xy || n < 1) return 0;
    vector<float> g((size_t)N);
    for (long i = 0; i < N; ++i) g[i] = gray_of(img + i * ch, ch);

    int found = 0;
    double md2 = (double)min_dist * min_dist;
    for (int s = 0; s < n; ++s) {
        float best = -1.f;
        long bi = -1;
        for (long i = 0; i < N; ++i) {
            if (g[i] <= best) continue;
            int x = (int)(i % w), y = (int)(i / w);
            bool ok = true;
            for (int t = 0; t < found && ok; ++t) {
                double ddx = x - out_xy[2 * t], ddy = y - out_xy[2 * t + 1];
                if (ddx * ddx + ddy * ddy < md2) ok = false;
            }
            if (ok) { best = g[i]; bi = i; }
        }
        if (bi < 0) break;
        out_xy[2 * found] = (int)(bi % w);
        out_xy[2 * found + 1] = (int)(bi / w);
        ++found;
    }
    return found;
}

API int histogram_peak_seeds(const uint8_t* img, int w, int h, int ch, int n,
    int min_gap, int* out_xy) {
    long N = (long)w * h;
    if (!img || !out_xy || n < 1) return 0;
    vector<float> g((size_t)N);
    long hist[256] = { 0 };
    for (long i = 0; i < N; ++i) {
        g[i] = gray_of(img + i * ch, ch);
        hist[(int)(g[i] + 0.5f)]++;
    }
    // light smoothing (5-bin moving average) so that noise spikes are not "peaks"
    double sm[256];
    for (int b = 0; b < 256; ++b) {
        double s = 0; int c = 0;
        for (int t = -2; t <= 2; ++t) {
            int bb = b + t;
            if (bb >= 0 && bb < 256) { s += hist[bb]; ++c; }
        }
        sm[b] = s / c;
    }
    vector<int> levels;
    for (int s = 0; s < n; ++s) {
        double best = -1; int bb = -1;
        for (int b = 0; b < 256; ++b) {
            bool ok = true;
            for (int L : levels) if (std::abs(b - L) < min_gap) { ok = false; break; }
            if (ok && sm[b] > best) { best = sm[b]; bb = b; }
        }
        if (bb < 0) break;
        levels.push_back(bb);
    }
    int found = 0;
    for (int L : levels) {
        // pixel closest to this gray level, preferring locally flat (interior) pixels
        double bestCost = std::numeric_limits<double>::max();
        long bi = -1;
        for (long i = 0; i < N; ++i) {
            double cost = std::fabs(g[i] - L) * 100.0;
            if (cost >= bestCost) continue;
            int x = (int)(i % w), y = (int)(i / w);
            double local = 0; int cn = 0;
            for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1); ++yy)
                for (int xx = std::max(0, x - 1); xx <= std::min(w - 1, x + 1); ++xx) {
                    local += std::fabs(g[(long)yy * w + xx] - g[i]);
                    ++cn;
                }
            cost += local / cn;
            bool dup = false;
            for (int t = 0; t < found; ++t)
                if (out_xy[2 * t] == x && out_xy[2 * t + 1] == y) { dup = true; break; }
            if (!dup && cost < bestCost) { bestCost = cost; bi = i; }
        }
        if (bi < 0) continue;
        out_xy[2 * found] = (int)(bi % w);
        out_xy[2 * found + 1] = (int)(bi / w);
        ++found;
    }
    return found;
}

// ===========================================================================
// THRESHOLDING  (input: 8-bit gray image; output: binary 0 / 255)
//   ONE rule for every method (lecture, slide 5: "if f(x,y) < T then 0 else 255"):
//       pixel >= T -> 255 (foreground),   pixel < T -> 0
//   so every reported T is "the FIRST gray level that becomes white"
//   (global Otsu, global optimal, every spectral T_k, every local T(x,y)).
//   T = 256 is allowed and means "no gray level is white" (e.g. Otsu on a flat
//   all-255 image).
//
//   The searches themselves (thr_otsu, thr_iterative, thr_multi_otsu, thr_modes,
//   the local formulas) still find the LAST BLACK level t, i.e. the split
//   "v <= t | v > t".  For integer v,  v > t  <=>  v >= t + 1,  and for a real t,
//   v > t  <=>  v >= floor(t) + 1.  The exported functions convert with exactly
//   these identities, so the binary images are the same as with "v > t"; only
//   the reported numbers are shifted to the lecture's meaning.
//
// method ids:
//   0 = Otsu                       (maximise between-class variance)
//   1 = Global iterative optimal   (see thr_optimal_global:
//                                   T0 from the 4 corner pixels (background) vs the rest,
//                                   G1 = {I < T}, G2 = {I >= T}, T_new = (mean(G1)+mean(G2))/2,
//                                   repeat until |T_new - T_old| < eps)
//   thr_iterative() (T0 = (Imin+Imax)/2, I <= T) is kept ONLY for block-wise local
//   thresholding, where a block has no meaningful "corners = background" assumption.
// ===========================================================================
static const double NANV = std::numeric_limits<double>::quiet_NaN();

// ---- Otsu: sigma_b^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2 -------------
static int thr_otsu(const long* hist, long N, double* curve) {
    double sumAll = 0.0;
    for (int i = 0; i < 256; ++i) sumAll += (double)i * hist[i];
    double wB = 0.0, sumB = 0.0, best = -1.0;
    int bestT = -1;
    for (int t = 0; t < 256; ++t) {
        wB += (double)hist[t];
        sumB += (double)t * hist[t];
        double wF = (double)N - wB;
        if (wB <= 0.0 || wF <= 0.0) { if (curve) curve[t] = 0.0; continue; }
        double mB = sumB / wB, mF = (sumAll - sumB) / wF;
        double var = wB * wF * (mB - mF) * (mB - mF) / ((double)N * (double)N);
        if (curve) curve[t] = var;
        if (var > best) { best = var; bestT = t; }
    }
    if (bestT < 0) bestT = (int)(sumAll / (double)N + 0.5);   // flat image
    return bestT;
}

// ---- Iterative optimal threshold (Ridler-Calvard) --------------------------
static int thr_iterative(const long* hist, long N) {
    (void)N;
    int imin = 0;   while (imin < 255 && hist[imin] == 0) ++imin;
    int imax = 255; while (imax > 0 && hist[imax] == 0) --imax;

    double T = 0.5 * (imin + imax);                 // T0 = (Imin + Imax) / 2
    const double EPS = 1e-3;
    for (int iter = 0; iter < 256; ++iter) {
        int ti = (int)std::floor(T);                // L: I <= T , H: I > T
        double n1 = 0, s1 = 0, n2 = 0, s2 = 0;
        for (int i = 0; i < 256; ++i) {
            if (i <= ti) { n1 += hist[i]; s1 += (double)i * hist[i]; }
            else { n2 += hist[i]; s2 += (double)i * hist[i]; }
        }
        if (n1 <= 0.0 || n2 <= 0.0) break;          // flat image
        double nT = 0.5 * (s1 / n1 + s2 / n2);      // (muL + muH) / 2
        bool done = std::fabs(nT - T) < EPS;        // |Tnew - Told| < eps
        T = nT;
        if (done) break;
    }
    int r = (int)std::floor(T);                     // same split as `pixel > T`
    return r < 0 ? 0 : (r > 255 ? 255 : r);
}

// ---- Global optimal (iterative) threshold ----------------------------------
//   1. Initial segmentation: the 4 corner pixels = background, all the rest = object
//        muB = (sum of the 4 corners) / 4
//        muO = (total sum - corner sum) / (N - 4)
//        T0  = (muB + muO) / 2
//   2. Divide the image into  G1 = { I <  T }  and  G2 = { I >= T }
//   3. muB = mean(G1),  muO = mean(G2),   T_new = (muB + muO) / 2
//   4. repeat 2-3 until |T_new - T| < eps
// The group means are computed on the 256-bin histogram (identical to looping over
// every pixel, but O(256) instead of O(N) per iteration).
//
// Small / degenerate images: the corner set is built from the DISTINCT corner indices
// (a 1xN, Nx1 or 1x1 image has duplicated corners).  The "background" is the set of
// distinct corners, the "object" is everything else; if the object set is empty
// (image with <= 4 pixels, all of them corners) or the initial threshold cannot split
// the data, the algorithm falls back to the global mean as T0.
//
// Returns the integer threshold Ti = ceil(T) so that  (I >= T) == (I >= Ti)  for
// integer gray levels.  The binary image is then out = gray >= Ti ? 255 : 0.
// trace (optional): receives T0, then every updated T (max `trace_cap` values);
//                   *trace_n = number of values written.
static int thr_optimal_global(const uint8_t* gray, int w, int h, const long* hist, long N,
    double* trace = nullptr, int trace_cap = 0, int* trace_n = nullptr) {
    double totalSum = 0.0;
    for (int i = 0; i < 256; ++i) totalSum += (double)i * (double)hist[i];

    // ---- distinct corner pixels ----
    long idx[4] = { 0, (long)w - 1, (long)(h - 1) * w, N - 1 };
    long uniq[4];
    int nc = 0;
    for (int k = 0; k < 4; ++k) {
        bool dup = false;
        for (int j = 0; j < nc; ++j) if (uniq[j] == idx[k]) { dup = true; break; }
        if (!dup) uniq[nc++] = idx[k];
    }
    double cornerSum = 0.0;
    for (int j = 0; j < nc; ++j) cornerSum += (double)gray[uniq[j]];

    // ---- initial threshold from the corner assumption ----
    double T;
    long nObj = N - nc;
    if (nObj > 0) {
        double muB = cornerSum / (double)nc;                    // = cornerSum / 4 for a normal image
        double muO = (totalSum - cornerSum) / (double)nObj;     // = (total - corners) / (N - 4)
        T = 0.5 * (muB + muO);
    }
    else {
        T = totalSum / (double)N;                               // nothing but corners: use the mean
    }
    int n_tr = 0;
    if (trace && n_tr < trace_cap) trace[n_tr++] = T;

    // ---- iterate:  G1 = {I < T},  G2 = {I >= T} ----
    const double EPS = 1e-3;
    for (int iter = 0; iter < 256; ++iter) {
        int ti = (int)std::ceil(T);              // I < T  <=>  I < ceil(T)  (I integer)
        if (ti < 0) ti = 0;
        if (ti > 256) ti = 256;
        double n1 = 0.0, s1 = 0.0, n2 = 0.0, s2 = 0.0;
        for (int i = 0; i < 256; ++i) {
            if (i < ti) { n1 += (double)hist[i]; s1 += (double)i * (double)hist[i]; }
            else { n2 += (double)hist[i]; s2 += (double)i * (double)hist[i]; }
        }
        if (n1 <= 0.0 || n2 <= 0.0) break;       // empty group (flat image / T outside the data): keep T
        double nT = 0.5 * (s1 / n1 + s2 / n2);   // (mu_G1 + mu_G2) / 2
        bool done = std::fabs(nT - T) < EPS;
        T = nT;
        if (trace && n_tr < trace_cap) trace[n_tr++] = T;
        if (done) break;
    }
    if (trace_n) *trace_n = n_tr;
    double c = std::ceil(T);
    return c < 0.0 ? 0 : (c > 255.0 ? 255 : (int)c);
}

static int thr_dispatch(int method, const long* hist, long N, double* curve) {
    (void)method;                      // global method 1 is handled by thr_optimal_global()
    return thr_otsu(hist, N, curve);
}

// Global threshold over the whole image.   out = gray >= T ? 255 : 0
//   hist_out : int32[256]   gray-level histogram
//   curve_out: double[256]  Otsu -> curve_out[T] = between-class variance of the split
//                                   "v < T | v >= T"  (curve_out[0] = NaN: nothing is
//                                   below 0), so its maximum is at the returned T;
//                           iterative -> all NaN (no curve)
// Returns T = first white gray level (0..256; 256 = no pixel is white), or <0 on
// bad arguments.
API int global_threshold(const uint8_t* gray, int w, int h, int method,
    uint8_t* out, int32_t* hist_out, double* curve_out) {
    if (!gray || !out || w <= 0 || h <= 0 || method < 0 || method > 1) return -1;
    long N = (long)w * h;
    long hist[256] = { 0 };
    for (long i = 0; i < N; ++i) hist[gray[i]]++;
    if (hist_out) for (int i = 0; i < 256; ++i) hist_out[i] = (int32_t)hist[i];
    if (curve_out) for (int i = 0; i < 256; ++i) curve_out[i] = NANV;
    if (method == 1) {
        // Global optimal threshold; binary convention: I >= T -> 255
        int Ti = thr_optimal_global(gray, w, h, hist, N);     // Ti = ceil(T)
        for (long i = 0; i < N; ++i) out[i] = gray[i] >= Ti ? 255 : 0;
        return Ti;
    }
    // Otsu: thr_otsu() finds the last black level t (split "v <= t | v > t") and
    // fills curve[t].  First white level T = t + 1 (v > t <=> v >= t + 1), and the
    // curve is shifted by one so that curve_out[T] belongs to the split "< T | >= T".
    double curve[256];
    int t = thr_dispatch(method, hist, N, curve);
    int T = t + 1;                                               // 1..256
    if (curve_out)
        for (int i = 1; i < 256; ++i) curve_out[i] = curve[i - 1];   // curve_out[0] stays NaN
    for (long i = 0; i < N; ++i) out[i] = gray[i] >= T ? 255 : 0;  // T = 256: nothing white
    return T;
}

// ===========================================================================
// SPECTRAL (multi-level) THRESHOLDING  -- histogram with MORE than 2 modes
//   n_classes classes need n_classes-1 thresholds  T_1 < T_2 < ...
//   a gray level v belongs to class c = #{ k : v >= T_k }   (same "v >= T" rule:
//   T_k = first gray level of class k; class 0 = [0, T_1 - 1], ..., last = [T_K-1, 255])
//   All three searches below return the LAST gray level of each class (t_k); the
//   exported function converts once, after any method: T_k = t_k + 1.
//
//   method 0 = Multi-Otsu     : maximise the between-class variance over all
//                               possible splits into K classes (exact, by
//                               dynamic programming on the 256-bin histogram)
//   method 1 = Histogram modes: smooth the histogram, keep the K most PROMINENT
//                               significant peaks (modes), put T_k at the deepest
//                               valley between two neighbouring modes
//   method 2 = Recursive, gray-level intervals (Negm's version): Sonka's recursive
//                               thresholding where a "region" is a gray-level interval
//                               [a..b]: most prominent peak -> cut at the valleys on
//                               both sides -> repeat inside every interval until each
//                               has one significant peak.  No K.  Gives ONE global
//                               set of thresholds.
//   spectral_recursive() (below) = the same algorithm on CONNECTED image regions
//                               (lecture reading, default in the app): every region
//                               gets its own thresholds.
//
//   Peaks (shared by method 1, method 2 and spectral_recursive):
//     histogram of the pixels being analysed (whole image or one region) -> box
//     smoothing -> local maxima with their PROMINENCE.  A peak is SIGNIFICANT if
//       prominence >= min_prom_rel * (tallest smoothed bin of that histogram)
//     (relative to the analysed histogram, not to the image size, because sub-regions
//     can be tiny compared to the image).  Peaks are always ranked by prominence, so a
//     narrow spike on top of a hill does not beat a separate hill.
// ===========================================================================
static int thr_multi_otsu(const long* hist, long N, int K, int* thr) {
    double P[257], S[257];
    P[0] = S[0] = 0.0;
    for (int i = 0; i < 256; ++i) {
        P[i + 1] = P[i] + (double)hist[i] / (double)N;
        S[i + 1] = S[i] + (double)i * (double)hist[i] / (double)N;
    }
    // class [a..b]:  w * mu^2 = (sum of i*p)^2 / w   (maximising the sum of these
    // over all classes == maximising the between-class variance)
    auto cost = [&](int a, int b) -> double {
        double wgt = P[b + 1] - P[a];
        if (wgt <= 1e-12) return 0.0;
        double m = S[b + 1] - S[a];
        return m * m / wgt;
        };
    const double NEG = -1e300;
    vector<double> best((size_t)(K + 1) * 256, NEG);
    vector<int> arg((size_t)(K + 1) * 256, 0);
    for (int t = 0; t < 256; ++t) best[(size_t)256 + t] = cost(0, t);
    for (int m = 2; m <= K; ++m) {
        for (int t = m - 1; t < 256; ++t) {
            double bv = NEG;
            int bs = m - 2;
            for (int s = m - 2; s < t; ++s) {
                double v = best[(size_t)(m - 1) * 256 + s] + cost(s + 1, t);
                if (v > bv) { bv = v; bs = s; }
            }
            best[(size_t)m * 256 + t] = bv;
            arg[(size_t)m * 256 + t] = bs;
        }
    }
    int t = 255;
    for (int m = K; m >= 2; --m) {
        int s = arg[(size_t)m * 256 + t];
        thr[m - 2] = s;                 // last gray level of class m-1
        t = s;
    }
    return K - 1;
}

// ---- peaks of a (smoothed) histogram together with their PROMINENCE ------------------
// prominence = height of the peak above the higher of the two valleys that separate it
// from a taller peak (or from the end of the histogram).  The histogram is 0 outside
// 0..255, so a peak sitting at gray level 0 or 255 is judged like any other peak: a real
// one (black background) is huge, a small rise towards 255 has a tiny prominence.
struct HistPeak { int bin; double height, prom; };

static void box_smooth2(const double* in, double* out, int r) {      // box filter, 2 passes
    double a[256], b[256];
    for (int i = 0; i < 256; ++i) a[i] = in[i];
    for (int pass = 0; pass < 2 && r > 0; ++pass) {
        for (int i = 0; i < 256; ++i) {
            double s = 0.0; int c = 0;
            for (int t = -r; t <= r; ++t) {
                int j = i + t;
                if (j >= 0 && j < 256) { s += a[j]; ++c; }
            }
            b[i] = s / c;
        }
        for (int i = 0; i < 256; ++i) a[i] = b[i];
    }
    for (int i = 0; i < 256; ++i) out[i] = a[i];
}

static vector<HistPeak> find_peaks(const double* sm) {               // sorted by bin
    double pad[258];
    pad[0] = 0.0; pad[257] = 0.0;
    for (int i = 0; i < 256; ++i) pad[i + 1] = sm[i];
    vector<HistPeak> pk;
    for (int i = 1; i <= 256; ++i) {
        double h = pad[i];
        if (!(h > 0.0 && h > pad[i - 1] && h >= pad[i + 1])) continue;
        double lmin = h, rmin = h;
        for (int j = i - 1; j >= 0; --j) { if (pad[j] > h) break; lmin = std::min(lmin, pad[j]); }
        for (int j = i + 1; j <= 257; ++j) { if (pad[j] > h) break; rmin = std::min(rmin, pad[j]); }
        pk.push_back({i - 1, h, h - std::max(lmin, rmin)});
    }
    return pk;
}

// deepest valley between two peaks a < b (middle of the lowest plateau)
static int valley_between(const double* sm, int a, int b) {
    double mn = 1e300;
    for (int j = a; j <= b; ++j) mn = std::min(mn, sm[j]);
    int first = -1, last = -1;
    for (int j = a; j <= b; ++j)
        if (sm[j] <= mn + 1e-9) { if (first < 0) first = j; last = j; }
    return (first + last) / 2;
}

// significant peaks of a smoothed histogram (sorted by bin):
//   prominence >= min_prom_rel * (tallest smoothed bin of THIS histogram)
static vector<HistPeak> significant_peaks(const double* sm, double min_prom_rel) {
    double tallest = 0.0;
    for (int i = 0; i < 256; ++i) tallest = std::max(tallest, sm[i]);
    double min_prom = std::max(0.0, min_prom_rel) * tallest;
    vector<HistPeak> sig;
    for (const HistPeak& p : find_peaks(sm)) if (p.prom >= min_prom) sig.push_back(p);
    return sig;
}

// ranking used everywhere: more prominent first (ties: taller, then darker)
static bool more_prominent(const HistPeak& a, const HistPeak& b) {
    if (a.prom != b.prom) return a.prom > b.prom;
    if (a.height != b.height) return a.height > b.height;
    return a.bin < b.bin;
}

// Lecture slide 18: "find the most significant peak, determine two thresholds as local
// minima on either side of it".  sig = significant peaks sorted by bin (>= 2 of them).
// Most significant = most prominent.  The cuts are the deepest valleys towards the
// nearest significant peak on each side, returned as LAST BLACK levels (-1 = no cut):
//   lower part = [.. lo],  middle part (holds the peak) = [lo+1 .. hi],  upper = [hi+1 ..]
// (the valley bin itself goes to the darker side, as in thr_modes).
static void cuts_around_top(const double* sm, const vector<HistPeak>& sig, int& top_bin, int& lo, int& hi) {
    size_t top = 0;
    for (size_t i = 1; i < sig.size(); ++i) if (more_prominent(sig[i], sig[top])) top = i;
    top_bin = sig[top].bin;
    lo = hi = -1;
    if (top > 0) lo = std::min(valley_between(sm, sig[top - 1].bin, top_bin), top_bin - 1);
    if (top + 1 < sig.size()) hi = std::max(valley_between(sm, top_bin, sig[top + 1].bin), top_bin);
}

// method 1: the K most PROMINENT significant peaks (min separation kept), one pass
static int thr_modes(const long* hist, int K, int smooth_r, double min_prom_rel, int* thr, int* peaks) {
    double h0[256], sm[256];
    for (int i = 0; i < 256; ++i) h0[i] = (double)hist[i];
    box_smooth2(h0, sm, smooth_r);
    vector<HistPeak> cand = significant_peaks(sm, min_prom_rel);
    std::sort(cand.begin(), cand.end(), more_prominent);
    int minsep = std::max(8, 2 * smooth_r);
    vector<int> chosen;
    for (size_t c = 0; c < cand.size() && (int)chosen.size() < K; ++c) {
        bool ok = true;
        for (int q : chosen) if (std::abs(cand[c].bin - q) < minsep) { ok = false; break; }
        if (ok) chosen.push_back(cand[c].bin);
    }
    std::sort(chosen.begin(), chosen.end());
    for (size_t i = 0; i < chosen.size() && i < 16; ++i) peaks[i] = chosen[i];
    int nt = 0;
    for (size_t i = 0; i + 1 < chosen.size(); ++i) thr[nt++] = valley_between(sm, chosen[i], chosen[i + 1]);
    return nt;
}

// method 2: RECURSIVE thresholding on GRAY-LEVEL INTERVALS (Negm's version of Sonka's
// algorithm "Recursive multi-spectral thresholding", lecture slide 18).  One spectral band,
// so a region = the pixels whose gray level lies in [a..b].  Histogram of the region ->
// smooth -> significant peaks.
//   * 0 or 1 significant peak : the region is final
//   * otherwise : take the most prominent peak, cut at the valley on each side (towards
//     the neighbouring significant peak), which splits the region into up to 3
//     sub-regions, and repeat the same steps inside every sub-region.
// Returns last black levels in thr (converted to first white levels by the caller).
static void rec_interval(const long* hist, int a, int b, int smooth_r, double min_prom_rel,
                         vector<int>& thr, vector<int>& leafPeaks) {
    double h0[256] = {0}, sm[256];
    for (int i = a; i <= b; ++i) h0[i] = (double)hist[i];
    box_smooth2(h0, sm, smooth_r);
    vector<HistPeak> sig = significant_peaks(sm, min_prom_rel);
    if (sig.size() < 2 || thr.size() > 13) {
        if (sig.size() == 1) leafPeaks.push_back(sig[0].bin);
        return;
    }
    int pk, lo, hi;
    cuts_around_top(sm, sig, pk, lo, hi);
    if (lo >= 0) thr.push_back(lo);
    if (hi >= 0) thr.push_back(hi);
    if (lo >= 0) rec_interval(hist, a, lo, smooth_r, min_prom_rel, thr, leafPeaks);
    rec_interval(hist, lo >= 0 ? lo + 1 : a, hi >= 0 ? hi : b, smooth_r, min_prom_rel, thr, leafPeaks);
    if (hi >= 0) rec_interval(hist, hi + 1, b, smooth_r, min_prom_rel, thr, leafPeaks);
}

// gray         : uint8 image
// method       : 0 Multi-Otsu, 1 K most prominent peaks, 2 recursive on gray-level intervals
// n_classes    : K (methods 0 and 1; ignored by method 2, which finds its own number)
// smooth_radius: histogram smoothing (methods 1, 2)
// min_prom_rel : a peak is significant if its prominence >= min_prom_rel * the tallest
//                smoothed bin (a FRACTION, e.g. 0.05; methods 1, 2)
// out          : uint8, class c painted with c*255/(classes-1)  (evenly spaced grays)
// labels       : uint8 class index per pixel
// hist_out     : int32[256]
// thr_out      : int32[16]   thresholds T_k found = first gray level of class k (rest = -1)
// peaks_out    : int32[16]   modes found by method 1 / the peak left in every final region (2)
// means_out    : double[16]  mean gray level of every class
// sep_out      : separability  sigma_B^2 / sigma_T^2  of the final classes
// Returns the number of thresholds found (classes = that + 1) or <0 on error.
API int spectral_threshold(const uint8_t* gray, int w, int h, int method, int n_classes,
    int smooth_radius, double min_prom_rel, uint8_t* out, uint8_t* labels,
    int32_t* hist_out, int32_t* thr_out, int32_t* peaks_out,
    double* means_out, double* sep_out) {
    if (!gray || !out || w <= 0 || h <= 0 || method < 0 || method > 2 ||
        n_classes < 2 || n_classes > 16) return -1;
    long N = (long)w * h;
    long hist[256] = { 0 };
    for (long i = 0; i < N; ++i) hist[gray[i]]++;
    for (int i = 0; i < 256; ++i) if (hist_out) hist_out[i] = (int32_t)hist[i];
    for (int i = 0; i < 16; ++i) {
        if (thr_out) thr_out[i] = -1;
        if (peaks_out) peaks_out[i] = -1;
        if (means_out) means_out[i] = 0.0;
    }
    int nz = 0;
    for (int i = 0; i < 256; ++i) if (hist[i] > 0) ++nz;
    int K = std::min(n_classes, nz);
    int sr = std::max(0, smooth_radius);

    int thr[16], peaks[16];
    for (int i = 0; i < 16; ++i) { thr[i] = -1; peaks[i] = -1; }
    int nt = 0;
    if (method == 2) {
        vector<int> t, lp;
        rec_interval(hist, 0, 255, sr, min_prom_rel, t, lp);
        std::sort(t.begin(), t.end());
        t.erase(std::unique(t.begin(), t.end()), t.end());
        std::sort(lp.begin(), lp.end());
        for (size_t i = 0; i < t.size() && nt < 15; ++i) thr[nt++] = t[i];
        for (size_t i = 0; i < lp.size() && i < 16; ++i) peaks[i] = lp[i];
    } else if (K >= 2) {
        if (method == 0) nt = thr_multi_otsu(hist, N, K, thr);
        else nt = thr_modes(hist, K, sr, min_prom_rel, thr, peaks);
    }
    // last gray level of a class t_k -> first gray level of the next class T_k = t_k + 1
    // (v > t_k <=> v >= t_k + 1 for integer v, so the classes do not change)
    for (int i = 0; i < nt; ++i) thr[i] += 1;
    for (int i = 0; i < nt; ++i) if (thr_out) thr_out[i] = thr[i];
    for (int i = 0; i < 16; ++i) if (peaks_out) peaks_out[i] = peaks[i];

    int classes = nt + 1;
    uint8_t cls[256], paint[16];
    for (int v = 0; v < 256; ++v) {
        int c = 0;                                   // c = #{ k : v >= T_k }
        for (int k = 0; k < nt; ++k) if (v >= thr[k]) ++c;
        cls[v] = (uint8_t)c;
    }
    for (int c = 0; c < classes; ++c)
        paint[c] = classes > 1 ? (uint8_t)((c * 255 + (classes - 1) / 2) / (classes - 1)) : 0;

    double wsum[16] = { 0 }, msum[16] = { 0 }, mu = 0.0, var = 0.0;
    for (int v = 0; v < 256; ++v) {
        mu += (double)v * hist[v] / (double)N;
        wsum[cls[v]] += (double)hist[v];
        msum[cls[v]] += (double)v * hist[v];
    }
    for (int v = 0; v < 256; ++v) var += ((double)v - mu) * ((double)v - mu) * hist[v] / (double)N;
    double sb = 0.0;
    for (int c = 0; c < classes; ++c) {
        if (wsum[c] <= 0.0) continue;
        double m = msum[c] / wsum[c];
        sb += (wsum[c] / (double)N) * (m - mu) * (m - mu);
        if (means_out) means_out[c] = m;
    }
    if (sep_out) *sep_out = var > 1e-12 ? sb / var : 0.0;

    for (long i = 0; i < N; ++i) {
        uint8_t c = cls[gray[i]];
        if (labels) labels[i] = c;
        out[i] = paint[c];
    }
    return nt;
}

// ===========================================================================
// RECURSIVE SPECTRAL THRESHOLDING ON CONNECTED REGIONS
// (Sonka, Algorithm "Recursive multi-spectral thresholding", lecture slide 18)
//   1. Initialise the whole image as a single region.
//   2. Compute a smoothed histogram of the region, find the most significant peak and
//      determine two thresholds as local minima on either side of it.
//   3. Segment the region into sub-regions according to these thresholds.
//      "Regions for the next processing steps are those in the segmented image."
//   4. Repeat steps 2-3 for each region until each region's histogram contains only
//      one significant peak.
// Our reading of step 3: the pixels of the region are split into  v < T_lo,
// T_lo <= v < T_hi  and  v >= T_hi  (rule "pixel >= T", lecture slide 5), and every
// 4-CONNECTED component of each part becomes a new region.  So every region gets its
// OWN thresholds from its OWN histogram (unlike method 2 of spectral_threshold, where a
// region is a gray-level interval and the thresholds are global).
//   - peaks: smoothed histogram (box filter, 2 passes), significant if
//     prominence >= min_prom_rel * tallest smoothed bin of the region; most significant
//     = most prominent; T_lo / T_hi = first white level after the deepest valley towards
//     the nearest significant peak on the left / right (no peak on a side -> no cut).
//   - a region is final if it has <= 1 significant peak, fewer than min_region_size
//     pixels, is at depth max_depth, or if the split changes nothing (one part, one
//     component).
//   - explicit work stack (no C++ recursion) and iterative flood fill.
// Cost: every level of the tree touches each pixel O(1) times (histogram, split, flood
// fill) plus O(256 * (2r+1)) per region for the smoothed histogram, so about
// O(depth * N + regions * 256 * r).
//
// out         : uint8, every final region painted with its mean gray (rounded)
// labels      : int32, final region id per pixel (0..n-1, ordered by mean gray)
// hist_out    : int32[256] histogram of the whole image
// thr_top     : int32[2]   cuts of the FIRST split of the whole image (first white
//               levels, ascending); *n_thr_top = how many (0..2)
// peaks_top   : int32[16]  significant peaks of the whole image; *n_peaks_top = how many
// region_info : int32[max_regions * 5]  per region (in id order):
//               id, min gray, max gray, pixel count, round(mean * 10)
// Returns the number of regions (all pixels are labelled even if > max_regions), or <0.
// ===========================================================================
API int spectral_recursive(const uint8_t* gray, int w, int h, int smooth_radius, double min_prom_rel,
    int min_region_size, int max_depth,
    uint8_t* out, int32_t* labels, int32_t* hist_out,
    int32_t* thr_top, int* n_thr_top, int32_t* peaks_top, int* n_peaks_top,
    int32_t* region_info, int max_regions) {
    if (!gray || !out || !labels || w <= 0 || h <= 0) return -1;
    const long N = (long)w * h;
    const int sr = std::max(0, smooth_radius);
    if (min_region_size < 1) min_region_size = 1;
    if (max_depth < 0) max_depth = 0;
    if (n_thr_top) *n_thr_top = 0;
    if (n_peaks_top) *n_peaks_top = 0;
    if (hist_out) {
        long hh[256] = { 0 };
        for (long i = 0; i < N; ++i) hh[gray[i]]++;
        for (int i = 0; i < 256; ++i) hist_out[i] = (int32_t)hh[i];
    }

    struct Region { vector<int> px; int depth; };
    struct Final { long cnt; double sum; int mn, mx; };
    vector<Region> stack;
    vector<Final> fin;
    vector<int> lab((size_t)N, -1);
    vector<int> inreg((size_t)N, -1), seen((size_t)N, -1);   // stamps: no reset needed
    vector<uint8_t> part((size_t)N, 0);
    int stamp = 0;

    {
        Region all;
        all.depth = 0;
        all.px.resize((size_t)N);
        for (long i = 0; i < N; ++i) all.px[(size_t)i] = (int)i;
        stack.push_back(std::move(all));
    }
    auto finalize = [&](const vector<int>& px) {
        Final f{ 0, 0.0, 255, 0 };
        int id = (int)fin.size();
        for (int p : px) {
            int v = gray[p];
            lab[(size_t)p] = id;
            f.cnt++; f.sum += v;
            if (v < f.mn) f.mn = v;
            if (v > f.mx) f.mx = v;
        }
        fin.push_back(f);
        };

    static const int dx[4] = { 1, -1, 0, 0 };
    static const int dy[4] = { 0, 0, 1, -1 };
    vector<int> fill;
    bool first = true;
    while (!stack.empty()) {
        Region R = std::move(stack.back());
        stack.pop_back();
        bool top = first;
        first = false;
        long n = (long)R.px.size();
        if (!top && (n < min_region_size || R.depth >= max_depth)) { finalize(R.px); continue; }

        // ---- step 2: smoothed histogram of the region, significant peaks, two cuts ----
        double h0[256] = { 0 }, sm[256];
        for (int p : R.px) h0[gray[p]] += 1.0;
        box_smooth2(h0, sm, sr);
        vector<HistPeak> sig = significant_peaks(sm, min_prom_rel);
        if (top && peaks_top) {
            int k = 0;
            for (const HistPeak& p : sig) if (k < 16) peaks_top[k++] = p.bin;
            if (n_peaks_top) *n_peaks_top = k;
        }
        if (sig.size() <= 1 || n < min_region_size || R.depth >= max_depth) { finalize(R.px); continue; }
        int pk, lo, hi;
        cuts_around_top(sm, sig, pk, lo, hi);
        int T_lo = lo >= 0 ? lo + 1 : -1;               // first white levels (v >= T)
        int T_hi = hi >= 0 ? hi + 1 : -1;
        if (top) {
            int k = 0;
            if (T_lo >= 0 && thr_top) thr_top[k++] = T_lo;
            if (T_hi >= 0 && thr_top) thr_top[k++] = T_hi;
            if (n_thr_top) *n_thr_top = k;
        }

        // ---- step 3: split by the thresholds, then into 4-connected components ----
        int st = stamp++;
        for (int p : R.px) {
            int v = gray[p];
            inreg[(size_t)p] = st;
            part[(size_t)p] = (uint8_t)((T_lo >= 0 && v < T_lo) ? 0 : (T_hi >= 0 && v >= T_hi) ? 2 : 1);
        }
        vector<Region> kids;
        for (int s : R.px) {
            if (seen[(size_t)s] == st) continue;
            Region c;
            c.depth = R.depth + 1;
            seen[(size_t)s] = st;
            fill.clear();
            fill.push_back(s);
            uint8_t ps = part[(size_t)s];
            while (!fill.empty()) {
                int p = fill.back();
                fill.pop_back();
                c.px.push_back(p);
                int px = p % w, py = p / w;
                for (int d = 0; d < 4; ++d) {
                    int nx = px + dx[d], ny = py + dy[d];
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                    int q = ny * w + nx;
                    if (inreg[(size_t)q] != st || seen[(size_t)q] == st || part[(size_t)q] != ps) continue;
                    seen[(size_t)q] = st;
                    fill.push_back(q);
                }
            }
            kids.push_back(std::move(c));
        }
        if (kids.size() == 1) { finalize(kids[0].px); continue; }   // split changed nothing
        // ---- step 4: the sub-regions are processed in turn ----
        for (Region& c : kids) stack.push_back(std::move(c));
    }

    // ---- final regions ordered by mean gray: ids, painted image, region table ----
    int nreg = (int)fin.size();
    vector<int> order((size_t)nreg), newId((size_t)nreg);
    for (int i = 0; i < nreg; ++i) order[(size_t)i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return fin[(size_t)a].sum / fin[(size_t)a].cnt < fin[(size_t)b].sum / fin[(size_t)b].cnt; });
    for (int i = 0; i < nreg; ++i) newId[(size_t)order[(size_t)i]] = i;
    for (long i = 0; i < N; ++i) {
        int r = lab[(size_t)i];
        labels[i] = newId[(size_t)r];
        out[i] = clamp_u8(fin[(size_t)r].sum / fin[(size_t)r].cnt);
    }
    if (region_info)
        for (int i = 0; i < nreg && i < max_regions; ++i) {
            const Final& f = fin[(size_t)order[(size_t)i]];
            int32_t* row = region_info + (size_t)i * 5;
            row[0] = i; row[1] = f.mn; row[2] = f.mx; row[3] = (int32_t)f.cnt;
            row[4] = (int32_t)std::lround(f.sum / f.cnt * 10.0);
        }
    return nreg;
}

// ===========================================================================
// LOCAL THRESHOLDING  (non-uniform illumination)
//   method 0 = block-wise Otsu       (lecture: split into m x m sub-images,
//   method 1 = block-wise iterative    one threshold T_ij per block)
//       - blocks whose contrast (max-min) < min_contrast have no real modes,
//         they use the global threshold instead
//       - interpolate = 1 : bilinear interpolation of the block thresholds
//         between block centres (removes the visible block edges)
//   method 2 = adaptive mean   : T(x,y) = local mean - C          (param = C)
//   method 3 = Sauvola         : T = m * (1 + k * (s / 128 - 1))  (param = k)
//       (sliding window of size `block`, computed with integral images)
//   The formulas above give a real "last black" value T(x,y) (block methods: the
//   block's last black level, or its bilinear interpolation).  Every pixel then uses
//   the first white level  T'(x,y) = floor(T(x,y)) + 1  and
//   pixel >= T'(x,y) -> 255, else 0        (same pixels as  pixel > T(x,y)).
//   Without interpolation a block threshold t becomes T' = t + 1.
// tmap_out : uint8 image of T'(x,y) at every pixel, clamped to 0..255 for display
//            (T' can be < 0 = all white, or > 255 = all black, e.g. adaptive mean).
// ===========================================================================
API int local_threshold(const uint8_t* gray, int w, int h, int method, int block, double param,
    int interpolate, int min_contrast, uint8_t* out, uint8_t* tmap_out) {
    if (!gray || !out || w <= 0 || h <= 0 || method < 0 || method > 3 || block < 3) return -1;
    long N = (long)w * h;
    vector<float> T((size_t)N, 0.f);

    if (method <= 1) {
        long gh[256] = { 0 };
        for (long i = 0; i < N; ++i) gh[gray[i]]++;
        int Tg = (method == 0) ? thr_otsu(gh, N, nullptr) : thr_iterative(gh, N);

        int nbx = std::max(1, (w + block / 2) / block);       // equal-size blocks
        int nby = std::max(1, (h + block / 2) / block);
        vector<float> Tb((size_t)nbx * nby);
        for (int by = 0; by < nby; ++by) {
            for (int bx = 0; bx < nbx; ++bx) {
                int x0 = (int)((long)bx * w / nbx), x1 = (int)((long)(bx + 1) * w / nbx);
                int y0 = (int)((long)by * h / nby), y1 = (int)((long)(by + 1) * h / nby);
                long bh[256] = { 0 };
                long nb = 0;
                int lo = 255, hi = 0;
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x) {
                        int v = gray[(long)y * w + x];
                        bh[v]++; ++nb;
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                int t = Tg;
                if (nb > 0 && hi - lo >= min_contrast)
                    t = (method == 0) ? thr_otsu(bh, nb, nullptr) : thr_iterative(bh, nb);
                Tb[(size_t)by * nbx + bx] = (float)t;
            }
        }
        if (!interpolate) {
            for (int by = 0; by < nby; ++by)
                for (int bx = 0; bx < nbx; ++bx) {
                    int x0 = (int)((long)bx * w / nbx), x1 = (int)((long)(bx + 1) * w / nbx);
                    int y0 = (int)((long)by * h / nby), y1 = (int)((long)(by + 1) * h / nby);
                    for (int y = y0; y < y1; ++y)
                        for (int x = x0; x < x1; ++x) T[(size_t)y * w + x] = Tb[(size_t)by * nbx + bx];
                }
        }
        else {
            vector<int> xi0(w), xi1(w), yi0(h), yi1(h);
            vector<float> xt(w), yt(h);
            for (int x = 0; x < w; ++x) {
                double u = (x + 0.5) * nbx / (double)w - 0.5;
                if (u < 0) u = 0;
                if (u > nbx - 1) u = nbx - 1;
                int i0 = (int)std::floor(u);
                xi0[x] = i0; xi1[x] = std::min(i0 + 1, nbx - 1); xt[x] = (float)(u - i0);
            }
            for (int y = 0; y < h; ++y) {
                double u = (y + 0.5) * nby / (double)h - 0.5;
                if (u < 0) u = 0;
                if (u > nby - 1) u = nby - 1;
                int i0 = (int)std::floor(u);
                yi0[y] = i0; yi1[y] = std::min(i0 + 1, nby - 1); yt[y] = (float)(u - i0);
            }
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    float a = Tb[(size_t)yi0[y] * nbx + xi0[x]], b = Tb[(size_t)yi0[y] * nbx + xi1[x]];
                    float c = Tb[(size_t)yi1[y] * nbx + xi0[x]], d = Tb[(size_t)yi1[y] * nbx + xi1[x]];
                    float top = a + (b - a) * xt[x], bot = c + (d - c) * xt[x];
                    T[(size_t)y * w + x] = top + (bot - top) * yt[y];
                }
        }
    }
    else {
        int win = block | 1;                                   // odd window
        int r = win / 2;
        size_t W1 = (size_t)w + 1;
        vector<double> I((size_t)(h + 1) * W1, 0.0), I2((size_t)(h + 1) * W1, 0.0);
        for (int y = 0; y < h; ++y) {
            double rs = 0.0, rs2 = 0.0;
            for (int x = 0; x < w; ++x) {
                double v = gray[(long)y * w + x];
                rs += v; rs2 += v * v;
                I[(size_t)(y + 1) * W1 + x + 1] = I[(size_t)y * W1 + x + 1] + rs;
                I2[(size_t)(y + 1) * W1 + x + 1] = I2[(size_t)y * W1 + x + 1] + rs2;
            }
        }
        for (int y = 0; y < h; ++y) {
            int ya = std::max(0, y - r), yb = std::min(h - 1, y + r);
            for (int x = 0; x < w; ++x) {
                int xa = std::max(0, x - r), xb = std::min(w - 1, x + r);
                double area = (double)(xb - xa + 1) * (yb - ya + 1);
                double s = I[(size_t)(yb + 1) * W1 + xb + 1] - I[(size_t)ya * W1 + xb + 1]
                    - I[(size_t)(yb + 1) * W1 + xa] + I[(size_t)ya * W1 + xa];
                double mean = s / area, t;
                if (method == 2) {
                    t = mean - param;
                }
                else {
                    double s2 = I2[(size_t)(yb + 1) * W1 + xb + 1] - I2[(size_t)ya * W1 + xb + 1]
                        - I2[(size_t)(yb + 1) * W1 + xa] + I2[(size_t)ya * W1 + xa];
                    double var = s2 / area - mean * mean;
                    if (var < 0.0) var = 0.0;
                    t = mean * (1.0 + param * (std::sqrt(var) / 128.0 - 1.0));
                }
                T[(size_t)y * w + x] = (float)t;
            }
        }
    }
    for (long i = 0; i < N; ++i) {
        // first white level: v > T  <=>  v >= floor(T) + 1   (v integer, T real)
        double Tw = std::floor((double)T[i]) + 1.0;
        out[i] = (double)gray[i] >= Tw ? 255 : 0;
        if (tmap_out) tmap_out[i] = (uint8_t)(Tw < 0.0 ? 0.0 : (Tw > 255.0 ? 255.0 : Tw));
    }
    return 0;
}

// ===========================================================================
// AGGLOMERATIVE CLUSTERING  (lecture: start with every point as its own cluster,
// repeatedly merge the two closest clusters; the merges form a dendrogram that
// is cut at K clusters or at a maximum merge distance)
//
// A pixel-by-pixel version needs an N x N distance matrix, so (as in the
// "histogram-based segmentation" slide) the initial clusters are the occupied
// cells of a colour histogram with `levels` bins per channel.  Every cell is
// one weighted point (count = pixels in it, centre = their mean colour).
// If more than 1500 cells are occupied, `levels` is reduced automatically.
//
// linkage (lecture: the ways to measure the distance between two clusters)
//   0 = single   (minimum distance between their points)
//   1 = complete (maximum distance between their points)
//   2 = average  (mean distance over all point pairs, weighted by counts = UPGMA)
//   3 = Ward     (merge that increases the total within-cluster variance least)
//   4 = centroid ("distance between means": distance between the cluster means)
// Distances are updated with the Lance-Williams formulas (merge i and j into i+j,
// ni, nj, nk = pixel counts):
//   single   : d(k,i+j) = min(d(k,i), d(k,j))
//   complete : d(k,i+j) = max(d(k,i), d(k,j))
//   average  : d(k,i+j) = (ni d(k,i) + nj d(k,j)) / (ni+nj)
//   Ward     : D = delta (increase of the SSE); delta(k,i+j) =
//              ((ni+nk) delta(k,i) + (nj+nk) delta(k,j) - nk delta(i,j)) / (ni+nj+nk)
//   centroid : exact only on SQUARED distances, so D stores d2 = |mean_a - mean_b|^2:
//              d2(k,i+j) = ni/(ni+nj) d2(k,i) + nj/(ni+nj) d2(k,j)
//                          - ni nj/(ni+nj)^2 d2(i,j)
// The nearest neighbour of every cluster is cached so a run is ~O(M^2).
//
// Merge height (what heights_out and the dist_thr test use):
//   single / complete / average : the cluster distance itself (colour units)
//   Ward     : sqrt(2*delta/N) = rise of the RMS colour error
//   centroid : sqrt(d2) = distance between the two means (colour units)
//
// Inversions: single / complete / average / Ward are monotonic (every merge
// happens at a height >= the previous one), so the merge heights form an
// ultrametric and the dendrogram is a proper hierarchy.  Centroid linkage is NOT
// monotonic: after i and j merge, the new mean can be CLOSER to a third cluster k
// than i and j were to each other (e.g. three colours at the corners of an
// equilateral triangle of side s: the first merge is at s, the next one at
// s*sqrt(3)/2 < s).  The dendrogram then has "inversions".  (With 1-D gray values
// this cannot happen: the merged mean lies between i and j, so it is never closer
// to an outside cluster than the nearer of i, j; inversions need colour images.)
//
// stop: n_clusters (if dist_thr <= 0)  or  merge height > dist_thr (if dist_thr > 0)
//   Every step merges the current GLOBAL closest pair, and we stop at the first
//   merge whose height exceeds dist_thr.  For monotonic linkages that means no
//   remaining pair is below the threshold.  With centroid linkage a merge below
//   the threshold could in principle have come later (after an inversion); we
//   still stop at the first one above it -- acceptable and expected, the cut is
//   "merge while the closest pair is within dist_thr".
// heights_out : double[1500]  merge heights in merge order (see "Merge height" above;
//               for centroid linkage they are not necessarily increasing)
// info_out    : int32[4]  { initial clusters, bins/channel used, final clusters, merges }
// centers_out : float[1500*ch], counts_out : int32[1500]   (sorted by brightness)
// Returns the final number of clusters, or <0 on error.
// ===========================================================================
API int agglomerative_segment(const uint8_t* img, int w, int h, int ch, int levels, int linkage,
    int n_clusters, double dist_thr,
    uint8_t* out, int32_t* labels, float* centers_out,
    int32_t* counts_out, double* heights_out, int32_t* info_out) {
    const int MAXM = 1500;
    long N = (long)w * h;
    if (!img || !out || w <= 0 || h <= 0 || (ch != 1 && ch != 3) || linkage < 0 || linkage > 4)
        return -1;
    int maxLevels = (ch == 1) ? 256 : 32;
    if (levels < 2) levels = 2;
    if (levels > maxLevels) levels = maxLevels;

    // ---- initial clusters = occupied histogram cells ----
    vector<int> pixBin((size_t)N);
    int M = 0;
    for (;;) {
        size_t total = (ch == 1) ? (size_t)levels : (size_t)levels * levels * levels;
        vector<int> binOf(total, -1);
        M = 0;
        for (long i = 0; i < N; ++i) {
            size_t key;
            if (ch == 1) {
                key = (size_t)img[i] * levels / 256;
            }
            else {
                size_t r = (size_t)img[3 * i] * levels / 256;
                size_t g = (size_t)img[3 * i + 1] * levels / 256;
                size_t b = (size_t)img[3 * i + 2] * levels / 256;
                key = (r * levels + g) * levels + b;
            }
            if (binOf[key] < 0) binOf[key] = M++;
            pixBin[i] = binOf[key];
        }
        if (M <= MAXM || levels <= 2) break;
        --levels;
    }

    vector<double> sum((size_t)M * ch, 0.0), cnt((size_t)M, 0.0);
    for (long i = 0; i < N; ++i) {
        int b = pixBin[i];
        cnt[b] += 1.0;
        for (int c = 0; c < ch; ++c) sum[(size_t)b * ch + c] += img[i * ch + c];
    }
    vector<double> cen((size_t)M * ch);
    for (int i = 0; i < M; ++i)
        for (int c = 0; c < ch; ++c) cen[(size_t)i * ch + c] = sum[(size_t)i * ch + c] / cnt[i];

    // ---- distance matrix ----
    const double INF = std::numeric_limits<double>::max();
    vector<double> D((size_t)M * M, INF);
    for (int i = 0; i < M; ++i)
        for (int j = i + 1; j < M; ++j) {
            double d2 = 0.0;
            for (int c = 0; c < ch; ++c) {
                double d = cen[(size_t)i * ch + c] - cen[(size_t)j * ch + c];
                d2 += d * d;
            }
            double d = (linkage == 3) ? cnt[i] * cnt[j] / (cnt[i] + cnt[j]) * d2   // Ward delta
                : (linkage == 4) ? d2                                            // centroid: squared
                : std::sqrt(d2);
            D[(size_t)i * M + j] = D[(size_t)j * M + i] = d;
        }

    // ---- nearest-neighbour cache ----
    // Invariant (before every step): for every active k,
    //     nnd[k] = min over ALL active j != k of D[k][j],   nn[k] = that j.
    // rescan() scans the whole row (not only j > k) and nothing assumes that
    // distances only grow, so the cache does not rely on monotonicity / the
    // "reducibility" property.  After merging bj into bi only row/column bi
    // changes and bj disappears; every other D[k][j] is untouched.  For an active k:
    //   - nn[k] was bi or bj: its minimum may have moved anywhere -> full rescan(k);
    //   - otherwise nn[k] is still active and D[k][nn[k]] is unchanged, so it is
    //     still the minimum over the unchanged entries; the only new candidate
    //     is the new D[k][bi], which may be SMALLER than before (centroid linkage:
    //     the merged mean can move towards k) -> compare it and take it if smaller.
    // So the invariant holds again, and min_k nnd[k] is the EXACT global closest
    // pair at every step, also for the non-monotonic centroid linkage.
    vector<char> act((size_t)M, 1);
    vector<int> nn((size_t)M, -1), rep((size_t)M);
    vector<double> nnd((size_t)M, INF);
    auto rescan = [&](int k) {
        nn[k] = -1; nnd[k] = INF;
        for (int j = 0; j < M; ++j) {
            if (!act[j] || j == k) continue;
            if (D[(size_t)k * M + j] < nnd[k]) { nnd[k] = D[(size_t)k * M + j]; nn[k] = j; }
        }
        };
    for (int i = 0; i < M; ++i) { rep[i] = i; rescan(i); }

    int nact = M;
    int target = (dist_thr > 0.0) ? 1 : std::max(1, n_clusters);
    int nm = 0;
    while (nact > target) {
        int bi = -1;
        double bd = INF;
        for (int i = 0; i < M; ++i) if (act[i] && nn[i] >= 0 && nnd[i] < bd) { bd = nnd[i]; bi = i; }
        if (bi < 0) break;
        int bj = nn[bi];
        double height = (linkage == 3) ? std::sqrt(2.0 * bd / (double)N)
            : (linkage == 4) ? std::sqrt(bd)                   // centroid: D holds d2
            : bd;
        if (dist_thr > 0.0 && height > dist_thr) break;        // first merge above the threshold

        double ni = cnt[bi], nj = cnt[bj];
        for (int k = 0; k < M; ++k) {                      // Lance-Williams update
            if (!act[k] || k == bi || k == bj) continue;
            double dik = D[(size_t)bi * M + k], djk = D[(size_t)bj * M + k], nk = cnt[k], nd;
            switch (linkage) {
            case 0:  nd = std::min(dik, djk); break;
            case 1:  nd = std::max(dik, djk); break;
            case 2:  nd = (ni * dik + nj * djk) / (ni + nj); break;
            case 3:  nd = ((ni + nk) * dik + (nj + nk) * djk - nk * bd) / (ni + nj + nk); break;
            default: {                                      // centroid, on squared distances
                double nij = ni + nj;
                nd = (ni * dik + nj * djk) / nij - ni * nj / (nij * nij) * bd;
                if (nd < 0.0) nd = 0.0;                     // rounding: a squared distance is >= 0
                break;
            }
            }
            D[(size_t)bi * M + k] = D[(size_t)k * M + bi] = nd;
        }
        act[bj] = 0; --nact;
        cnt[bi] += cnt[bj];
        for (int c = 0; c < ch; ++c) sum[(size_t)bi * ch + c] += sum[(size_t)bj * ch + c];
        for (int b = 0; b < M; ++b) if (rep[b] == bj) rep[b] = bi;
        if (heights_out && nm < MAXM) heights_out[nm] = height;
        ++nm;

        rescan(bi);
        for (int k = 0; k < M; ++k) {
            if (!act[k] || k == bi) continue;
            if (nn[k] == bi || nn[k] == bj) rescan(k);
            else if (D[(size_t)k * M + bi] < nnd[k]) { nnd[k] = D[(size_t)k * M + bi]; nn[k] = bi; }
        }
    }

    // ---- final clusters, ordered by brightness ----
    vector<int> ids;
    for (int i = 0; i < M; ++i) if (act[i]) ids.push_back(i);
    auto bright = [&](int i) {
        double s = 0.0;
        for (int c = 0; c < ch; ++c) s += sum[(size_t)i * ch + c] / cnt[i];
        return s;
        };
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return bright(a) < bright(b); });
    vector<int> newId((size_t)M, -1);
    for (size_t t = 0; t < ids.size(); ++t) {
        int i = ids[t];
        newId[i] = (int)t;
        if (counts_out) counts_out[t] = (int32_t)cnt[i];
        for (int c = 0; c < ch; ++c)
            if (centers_out) centers_out[t * ch + c] = (float)(sum[(size_t)i * ch + c] / cnt[i]);
    }
    for (long i = 0; i < N; ++i) {
        int cl = newId[rep[pixBin[i]]];
        if (labels) labels[i] = cl;
        int root = ids[cl];
        for (int c = 0; c < ch; ++c)
            out[i * ch + c] = clamp_u8(sum[(size_t)root * ch + c] / cnt[root]);
    }
    if (info_out) {
        info_out[0] = M; info_out[1] = levels; info_out[2] = nact; info_out[3] = std::min(nm, MAXM);
    }
    return nact;
}

// ===========================================================================
// MEAN SHIFT SEGMENTATION  (Comaniciu & Meer, lecture slides)
//   feature space = (x, y, colour):  spatial bandwidth hs, range bandwidth hr
//   1. a window is started at every pixel
//   2. repeat: mean of the points inside the window  ->  move the window there
//      until the shift is < eps  (=> the window sits on a mode of the density)
//      kernel 0 = flat (uniform) window, kernel 1 = Gaussian-weighted window
//   3. the colour at the mode replaces the pixel  (= mean-shift filtering)
//   4. "merge windows that are within the width of the kernels": neighbouring
//      pixels whose modes are very close are joined, then adjacent regions whose
//      mean colours differ by <= hr * merge_frac are fused, and regions smaller
//      than min_size pixels are absorbed by the most similar neighbour.
//
// filtered : image after mean-shift filtering (colour of the mode)
// out      : regions painted with the mean colour of their original pixels
// labels   : region index per pixel (0..n-1)
// stats_out: double[1] = average number of iterations per pixel
// Returns the number of regions, or <0 on error.
// Cost ~ N * iterations * (pi*hs^2): use resize_area() first for big images.
// ===========================================================================
API void resize_area(const uint8_t* src, int sw, int sh, int ch, uint8_t* dst, int dw, int dh) {
    for (int y = 0; y < dh; ++y) {
        long y0 = (long)y * sh / dh;
        long y1 = std::max(y0 + 1, (long)(y + 1) * sh / dh);
        for (int x = 0; x < dw; ++x) {
            long x0 = (long)x * sw / dw;
            long x1 = std::max(x0 + 1, (long)(x + 1) * sw / dw);
            for (int c = 0; c < ch; ++c) {
                double s = 0.0;
                for (long yy = y0; yy < y1; ++yy)
                    for (long xx = x0; xx < x1; ++xx) s += src[(yy * sw + xx) * ch + c];
                dst[((long)y * dw + x) * ch + c] = clamp_u8(s / (double)((y1 - y0) * (x1 - x0)));
            }
        }
    }
}

static int uf_find(vector<int>& p, int a) {
    while (p[a] != a) { p[a] = p[p[a]]; a = p[a]; }
    return a;
}

API int mean_shift_segment(const uint8_t* img, int w, int h, int ch, double hs, double hr,
    int kernel, int max_iter, double eps, double merge_frac, int min_size,
    uint8_t* filtered, uint8_t* out, int32_t* labels, double* stats_out) {
    long N = (long)w * h;
    if (!img || !filtered || !out || w <= 0 || h <= 0 || (ch != 1 && ch != 3) ||
        hs < 1.0 || hr <= 0.0 || max_iter < 1) return -1;
    vector<float> X((size_t)N * ch), Y((size_t)N * ch);
    for (long i = 0; i < N * ch; ++i) X[i] = (float)img[i];
    const double hs2 = hs * hs, hr2 = hr * hr;
    long totalIters = 0;

    // ---- steps 1-3: mode seeking for every pixel ----
    for (int y0 = 0; y0 < h; ++y0) {
        for (int x0 = 0; x0 < w; ++x0) {
            long p0 = (long)y0 * w + x0;
            double cx = x0, cy = y0, cc[3] = { 0, 0, 0 };
            for (int c = 0; c < ch; ++c) cc[c] = X[p0 * ch + c];
            int it = 0;
            while (it < max_iter) {
                int xa = std::max(0, (int)std::ceil(cx - hs)), xb = std::min(w - 1, (int)std::floor(cx + hs));
                int ya = std::max(0, (int)std::ceil(cy - hs)), yb = std::min(h - 1, (int)std::floor(cy + hs));
                double sw = 0.0, sx = 0.0, sy = 0.0, sc[3] = { 0, 0, 0 };
                for (int yy = ya; yy <= yb; ++yy) {
                    double dy = yy - cy;
                    for (int xx = xa; xx <= xb; ++xx) {
                        double dx = xx - cx, ds2 = dx * dx + dy * dy;
                        if (ds2 > hs2) continue;
                        const float* q = &X[((long)yy * w + xx) * ch];
                        double dc2 = 0.0;
                        for (int c = 0; c < ch; ++c) { double d = q[c] - cc[c]; dc2 += d * d; }
                        if (dc2 > hr2) continue;
                        double wg = (kernel == 1) ? std::exp(-0.5 * (ds2 / hs2 + dc2 / hr2)) : 1.0;
                        sw += wg; sx += wg * xx; sy += wg * yy;
                        for (int c = 0; c < ch; ++c) sc[c] += wg * q[c];
                    }
                }
                ++it;
                if (sw <= 0.0) break;
                double nx = sx / sw, ny = sy / sw, dcol = 0.0;
                double ncc[3] = { 0, 0, 0 };
                for (int c = 0; c < ch; ++c) { ncc[c] = sc[c] / sw; double d = ncc[c] - cc[c]; dcol += d * d; }
                double shift = std::sqrt((nx - cx) * (nx - cx) + (ny - cy) * (ny - cy)) + std::sqrt(dcol);
                cx = nx; cy = ny;
                for (int c = 0; c < ch; ++c) cc[c] = ncc[c];
                if (shift < eps) break;
            }
            totalIters += it;
            for (int c = 0; c < ch; ++c) {
                Y[p0 * ch + c] = (float)cc[c];
                filtered[p0 * ch + c] = clamp_u8(cc[c]);
            }
        }
    }
    if (stats_out) stats_out[0] = (double)totalIters / (double)N;

    // ---- step 4: fuse pixels / regions whose modes are close ----
    vector<int> uf((size_t)N);
    vector<double> rs((size_t)N * ch);
    vector<long> rc((size_t)N, 1);
    for (long i = 0; i < N; ++i) {
        uf[i] = (int)i;
        for (int c = 0; c < ch; ++c) rs[i * ch + c] = Y[i * ch + c];
    }
    auto rdist = [&](int a, int b) {
        double s = 0.0;
        for (int c = 0; c < ch; ++c) {
            double d = rs[(size_t)a * ch + c] / rc[a] - rs[(size_t)b * ch + c] / rc[b];
            s += d * d;
        }
        return std::sqrt(s);
        };
    auto unite = [&](int a, int b) {              // a, b are roots, a != b
        if (rc[a] < rc[b]) std::swap(a, b);
        uf[b] = a;
        rc[a] += rc[b];
        for (int c = 0; c < ch; ++c) rs[(size_t)a * ch + c] += rs[(size_t)b * ch + c];
        };

    // (a) neighbouring pixels with practically identical filtered colour
    double tol1 = std::max(0.5, 0.05 * hr);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            long p = (long)y * w + x;
            for (int d = 0; d < 2; ++d) {
                int nx = x + (d == 0), ny = y + (d == 1);
                if (nx >= w || ny >= h) continue;
                long q = (long)ny * w + nx;
                double s = 0.0;
                for (int c = 0; c < ch; ++c) { double v = Y[p * ch + c] - Y[q * ch + c]; s += v * v; }
                if (std::sqrt(s) <= tol1) {
                    int a = uf_find(uf, (int)p), b = uf_find(uf, (int)q);
                    if (a != b) unite(a, b);
                }
            }
        }

    // collects the unique pairs of adjacent regions (roots)
    auto collect_edges = [&](vector<unsigned long long>& keys) {
        keys.clear();
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                long p = (long)y * w + x;
                int a = uf_find(uf, (int)p);
                for (int d = 0; d < 2; ++d) {
                    int nx = x + (d == 0), ny = y + (d == 1);
                    if (nx >= w || ny >= h) continue;
                    int b = uf_find(uf, (int)((long)ny * w + nx));
                    if (a == b) continue;
                    unsigned long long lo = (unsigned long long)std::min(a, b);
                    unsigned long long hi = (unsigned long long)std::max(a, b);
                    keys.push_back((lo << 32) | hi);
                }
            }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        };

    // (b) fuse adjacent regions whose mean colours are within hr * merge_frac
    double tol2 = hr * merge_frac;
    vector<unsigned long long> keys;
    for (int pass = 0; pass < 12; ++pass) {
        collect_edges(keys);
        struct E { double d; int a, b; };
        vector<E> es;
        es.reserve(keys.size());
        for (unsigned long long k : keys) {
            int a = (int)(k >> 32), b = (int)(k & 0xffffffffULL);
            es.push_back({ rdist(a, b), a, b });
        }
        std::sort(es.begin(), es.end(), [](const E& l, const E& r) { return l.d < r.d; });
        bool changed = false;
        for (const E& e : es) {
            if (e.d > tol2) break;
            int a = uf_find(uf, e.a), b = uf_find(uf, e.b);
            if (a == b) continue;
            if (rdist(a, b) <= tol2) { unite(a, b); changed = true; }
        }
        if (!changed) break;
    }

    // (c) absorb regions smaller than min_size into the most similar neighbour
    if (min_size > 1) {
        for (int pass = 0; pass < 30; ++pass) {
            collect_edges(keys);
            vector<int> bestNb((size_t)N, -1);
            vector<double> bestD((size_t)N, std::numeric_limits<double>::max());
            for (unsigned long long k : keys) {
                int a = (int)(k >> 32), b = (int)(k & 0xffffffffULL);
                double d = rdist(a, b);
                if (rc[a] < min_size && d < bestD[a]) { bestD[a] = d; bestNb[a] = b; }
                if (rc[b] < min_size && d < bestD[b]) { bestD[b] = d; bestNb[b] = a; }
            }
            vector<int> small;
            for (unsigned long long k : keys) {
                int a = (int)(k >> 32), b = (int)(k & 0xffffffffULL);
                if (rc[a] < min_size) small.push_back(a);
                if (rc[b] < min_size) small.push_back(b);
            }
            std::sort(small.begin(), small.end());
            small.erase(std::unique(small.begin(), small.end()), small.end());
            std::sort(small.begin(), small.end(), [&](int l, int r) { return rc[l] < rc[r]; });
            bool changed = false;
            for (int s : small) {
                int a = uf_find(uf, s);
                if (a != s || rc[a] >= min_size || bestNb[s] < 0) continue;
                int b = uf_find(uf, bestNb[s]);
                if (a == b) continue;
                unite(a, b);
                changed = true;
            }
            if (!changed) break;
        }
    }

    // ---- relabel 0..n-1 and paint region means of the ORIGINAL pixels ----
    vector<int> lab((size_t)N, -1);
    vector<double> osum;
    vector<long> ocnt;
    int n = 0;
    for (long i = 0; i < N; ++i) {
        int r = uf_find(uf, (int)i);
        if (lab[r] < 0) { lab[r] = n++; osum.resize((size_t)n * ch, 0.0); ocnt.resize((size_t)n, 0); }
        int l = lab[r];
        ocnt[l]++;
        for (int c = 0; c < ch; ++c) osum[(size_t)l * ch + c] += X[i * ch + c];
    }
    for (long i = 0; i < N; ++i) {
        int l = lab[uf_find(uf, (int)i)];
        if (labels) labels[i] = l;
        for (int c = 0; c < ch; ++c) out[i * ch + c] = clamp_u8(osum[(size_t)l * ch + c] / (double)ocnt[l]);
    }
    return n;
}
