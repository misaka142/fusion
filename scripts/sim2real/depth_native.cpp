// No Python headers required. Build with FP contraction disabled for 55 mm ties.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
struct Run {
    int start, end, parent;
    double lo[3], hi[3];
};

bool joined(const double* a, const double* b, double r2) {
    double x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
    return x*x + y*y + z*z <= r2;
}

int root(std::vector<Run>& runs, int i) {
    while (runs[i].parent != i) {
        runs[i].parent = runs[runs[i].parent].parent;
        i = runs[i].parent;
    }
    return i;
}

bool touches(const Run& a, const Run& b, const double* xyz, double radius) {
    for (int k=0; k<3; ++k)
        if (a.lo[k]-b.hi[k] > radius || b.lo[k]-a.hi[k] > radius) return false;
    // An interior point can be the only connection. Never approximate by endpoints.
    for (int i=a.start; i<a.end; ++i)
        for (int j=b.start; j<b.end; ++j)
            if (joined(xyz+3*i, xyz+3*j, radius*radius)) return true;
    return false;
}
}

// Connected raster runs need just one union per touching pair. Memory is O(n).
API int label_runs(const double* xyz, int n, double radius, int32_t* labels) noexcept {
    if (n < 1 || n > 2800) return -1;
    try {
        std::vector<Run> runs;
        runs.reserve(128);
        for (int i=0; i<n; ++i) {
            const double* p = xyz + 3*i;
            if (!i || !joined(p, p-3, radius*radius)) {
                runs.push_back({i, i+1, int(runs.size()), {p[0],p[1],p[2]}, {p[0],p[1],p[2]}});
            } else {
                auto& r = runs.back();
                r.end = i+1;
                for (int k=0; k<3; ++k) {
                    r.lo[k] = std::min(r.lo[k], p[k]);
                    r.hi[k] = std::max(r.hi[k], p[k]);
                }
            }
        }
        // Sweep along the axis with the greatest spread of run centres.
        // AABB separation rules out distant scanlines before any distance work.
        const int m = int(runs.size());
        std::vector<int> order(m);
        double sum[3]={}, squares[3]={};
        for (int i=0; i<m; ++i) {
            order[i]=i;
            for (int k=0; k<3; ++k) {
                double mid = runs[i].lo[k] + runs[i].hi[k];
                sum[k] += mid;
                squares[k] += mid*mid;
            }
        }
        for (int k=0; k<3; ++k) squares[k] -= sum[k]*sum[k]/m;
        int axis = int(std::max_element(squares, squares+3)-squares);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return runs[a].lo[axis] < runs[b].lo[axis];
        });
        int components = m;
        for (int a=0; a<m && components>1; ++a) {
            int i=order[a], group=root(runs,i);
            for (int b=a+1; b<m; ++b) {
                int j=order[b];
                if (runs[j].lo[axis]-runs[i].hi[axis] > radius) break;
                int other=root(runs,j);
                if (other==group || !touches(runs[i],runs[j],xyz,radius)) continue;
                runs[std::max(group,other)].parent=std::min(group,other);
                group=std::min(group,other);
                --components;
            }
        }
        int count = 0;
        for (int i=0; i<int(runs.size()); ++i) {
            int r = root(runs,i);
            int id = r == i ? count++ : labels[runs[r].start];
            std::fill(labels+runs[i].start, labels+runs[i].end, id);
        }
        return count;
    } catch (...) { return -1; }
}

// Preserve the full-image sampling lattice even when the search is cropped.
// The caller sizes out for every sample in the supplied strided float32 view.
API int project_band(const float* depth, int rows, int cols, int row_step, int col_step,
                     const double* params, double* out) {
    const double fx=params[0], fy=params[1], cx=params[2], cy=params[3];
    int n=0;
    for (int v=0; v<rows; ++v) {
        double y=v*params[4]-cy;
        double base=params[8]/fy*y+params[9];
        for (int u=0; u<cols; ++u) {
            double z=depth[v*row_step+u*col_step];
            if (!(z>=params[5] && z<=params[6])) continue;
            double x=u*params[4]-cx;
            double h=(params[7]/fx*x+base)*z;
            if (h<params[10] || h>params[11]) continue;
            out[3*n]=x*z/fx;
            out[3*n+1]=y*z/fy;
            out[3*n+2]=z;
            ++n;
        }
    }
    return n;
}
