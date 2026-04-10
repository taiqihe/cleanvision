#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

// Per-channel lookup tables: lut_x[i] = weight_x * (i / 255.0)^2
// Initialised once at module load; read-only thereafter (multiprocess-safe).
static float lut_r[256];
static float lut_g[256];
static float lut_b[256];

static void init_luts() {
    for (int i = 0; i < 256; ++i) {
        float f = i / 255.0f;
        float f2 = f * f;
        lut_r[i] = 0.241f * f2;
        lut_g[i] = 0.691f * f2;
        lut_b[i] = 0.068f * f2;
    }
}

/*
 * brightness_stats(img, percentiles)
 *
 * Single-pass computation of per-pixel brightness statistics for an RGB image.
 *
 * Per-pixel brightness:  b = sqrt(0.241*(r/255)^2 + 0.691*(g/255)^2 + 0.068*(b/255)^2)
 *
 * Algorithm:
 *   1. Compute b for each pixel via LUT lookups (avoids per-pixel FP multiply).
 *   2. Accumulate into a 256-bin integer histogram (bin = round(b * 255)).
 *   3. CDF-scan the histogram to read off requested percentiles in O(256).
 *   4. Accumulate running double sum for the mean (returned separately).
 *
 * Parameters
 * ----------
 * img         : H x W x 3 uint8 C-contiguous array (RGB)
 * percentiles : list of floats in [0, 100]
 *
 * Returns
 * -------
 * (percs, mean) : (float32 array of len(percentiles), float32 scalar)
 */
py::tuple brightness_stats(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> img,
    const std::vector<float>& percentiles
) {
    auto buf = img.request();
    if (buf.ndim != 3 || buf.shape[2] != 3)
        throw std::runtime_error("brightness_stats expects an H×W×3 uint8 array");

    const int H = static_cast<int>(buf.shape[0]);
    const int W = static_cast<int>(buf.shape[1]);
    const int N = H * W;
    const uint8_t* data = static_cast<const uint8_t*>(buf.ptr);

    uint32_t hist[256] = {};
    double   sum_b = 0.0;

    for (int i = 0; i < N; ++i) {
        uint8_t r = data[3 * i];
        uint8_t g = data[3 * i + 1];
        uint8_t b = data[3 * i + 2];

        float b_sq     = lut_r[r] + lut_g[g] + lut_b[b];
        float brightness = std::sqrt(b_sq);           // in [0, 1]
        sum_b += brightness;

        int bin = static_cast<int>(brightness * 255.0f);
        if (bin > 255) bin = 255;
        ++hist[bin];
    }

    // CDF scan — O(256)
    const int  n_percs = static_cast<int>(percentiles.size());
    auto       percs   = py::array_t<float>(n_percs);
    float*     pout    = percs.mutable_data();

    uint32_t cdf   = 0;
    int      p_idx = 0;

    for (int bin = 0; bin < 256 && p_idx < n_percs; ++bin) {
        cdf += hist[bin];
        while (p_idx < n_percs &&
               static_cast<float>(cdf) >= percentiles[p_idx] / 100.0f * static_cast<float>(N)) {
            pout[p_idx] = bin / 255.0f;
            ++p_idx;
        }
    }

    float mean_b = static_cast<float>(sum_b / N);
    return py::make_tuple(percs, mean_b);
}

PYBIND11_MODULE(_image_stats, m) {
    init_luts();
    m.doc() = "C++ accelerated image statistics for cleanvision";
    m.def(
        "brightness_stats", &brightness_stats,
        py::arg("img"), py::arg("percentiles"),
        "Single-pass brightness percentiles + mean for an H×W×3 uint8 RGB array.\n"
        "Returns (float32 percentile array, float32 mean)."
    );
}
