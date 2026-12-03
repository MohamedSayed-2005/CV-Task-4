// engine.cpp  --  Project 4 (part b): K-Means + Region Growing + Otsu + Iterative Optimal thresholding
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
        } else {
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
                } else {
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

    static const int dx[4] = {1, -1, 0, 0};
    static const int dy[4] = {0, 0, 1, -1};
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
        } else {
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
    long hist[256] = {0};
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
//   pixel > T  -> 255 (foreground),  pixel <= T -> 0 (background)
//
// method ids:
//   0 = Otsu                       (maximise between-class variance)
//   1 = Iterative optimal          (T0 = (Imin + Imax) / 2,
//                                   L = {I <= T}, H = {I > T},
//                                   T_new = (mean(L) + mean(H)) / 2,
//                                   repeat until |T_new - T_old| < eps)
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
            else         { n2 += hist[i]; s2 += (double)i * hist[i]; }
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

static int thr_dispatch(int method, const long* hist, long N, double* curve) {
    if (method == 1) return thr_iterative(hist, N);
    return thr_otsu(hist, N, curve);
}

// Global threshold over the whole image.
//   hist_out : int32[256]   gray-level histogram
//   curve_out: double[256]  Otsu -> between-class variance,
//                           iterative -> all NaN (no curve)
// Returns the threshold T (0..255), or <0 on bad arguments.
API int global_threshold(const uint8_t* gray, int w, int h, int method,
                         uint8_t* out, int32_t* hist_out, double* curve_out) {
    if (!gray || !out || w <= 0 || h <= 0 || method < 0 || method > 1) return -1;
    long N = (long)w * h;
    long hist[256] = {0};
    for (long i = 0; i < N; ++i) hist[gray[i]]++;
    if (hist_out) for (int i = 0; i < 256; ++i) hist_out[i] = (int32_t)hist[i];
    if (curve_out) for (int i = 0; i < 256; ++i) curve_out[i] = NANV;
    int T = thr_dispatch(method, hist, N, curve_out);
    for (long i = 0; i < N; ++i) out[i] = gray[i] > T ? 255 : 0;
    return T;
}
