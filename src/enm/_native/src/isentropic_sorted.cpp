// isentropic_sorted.cpp
//
// Mass and mass-weighted mean fields of the air in potential-temperature bins, column by column.
//
// Between neighbouring model levels theta and the fields are linear in pressure. Each such segment
// is clipped exactly at the bin edges (equal fractions of theta and of pressure), so the mass put in
// a bin is the pressure thickness of all the air in the column with theta in that bin, whatever its
// height: the column mass after sorting by theta. No monotonicity of theta is needed.
// Segments of uniform theta go wholly into the bin [edge[b], edge[b+1]) containing it.
//
// th, p   : (nlev, ncols), row-major, theta and pressure; either level order
// vars    : (nvars, nlev, ncols)
// edges   : (nbin+1,) increasing
// dp      : (nbin+2, ncols) out; pressure thickness (same units as p) of the air in each bin.
//           Row 0 is the air below edges[0], row nbin+1 the air above edges[nbin].
// vdp     : (nvars, nbin+2, ncols) out; integral of each field over dp of that air.

#include <algorithm>
#include <cmath>
#include <vector>

extern "C" {

void enm_sorted_theta_bins(
    const double* th, const double* p, const double* vars,
    long nlev, long ncols, long nvars,
    const double* edges, long nbin,
    double* dp, double* vdp
) {
    const long nrow = nbin + 2;

    #pragma omp parallel for schedule(static)
    for (long c = 0; c < ncols; ++c) {
        for (long b = 0; b < nrow; ++b) {
            dp[b * ncols + c] = 0.0;
            for (long v = 0; v < nvars; ++v) vdp[(v * nrow + b) * ncols + c] = 0.0;
        }
        for (long l = 0; l + 1 < nlev; ++l) {
            const double t0 = th[l * ncols + c], t1 = th[(l + 1) * ncols + c];
            const double seg = std::fabs(p[(l + 1) * ncols + c] - p[l * ncols + c]);
            const double lo = std::min(t0, t1), hi = std::max(t0, t1);
            // row of a value: number of edges <= value
            long b = std::upper_bound(edges, edges + nbin + 1, lo) - edges;
            double x0 = lo;
            while (true) {
                const double x1 = (b <= nbin) ? std::min(hi, edges[b]) : hi;
                const double frac = (hi > lo) ? (x1 - x0) / (hi - lo) : 1.0;
                const double m = seg * frac;
                dp[b * ncols + c] += m;
                // linear field: mean over the piece is its value at the middle of the piece
                const double w = (hi > lo) ? (0.5 * (x0 + x1) - t0) / (t1 - t0) : 0.5;
                for (long v = 0; v < nvars; ++v) {
                    const double f0 = vars[(v * nlev + l) * ncols + c];
                    const double f1 = vars[(v * nlev + l + 1) * ncols + c];
                    vdp[(v * nrow + b) * ncols + c] += m * (f0 + w * (f1 - f0));
                }
                if (b > nbin || hi <= edges[b]) break;
                x0 = edges[b];
                ++b;
            }
        }
    }
}

} // extern "C"
