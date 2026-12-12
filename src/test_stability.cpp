#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>

using namespace std;

const double D = 1.0;
const double L = 1.0;
const double SIGMA0 = 0.05;

vector<double> init_gaussian(int N, double dx) {
    vector<double> grid(N * N, 0.0);
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        double y = (i + 0.5) * dx - 0.5 * L;
        for (int j = 0; j < N; ++j) {
            double x = (j + 0.5) * dx - 0.5 * L;
            double val = exp(-(x * x + y * y) / (2.0 * SIGMA0 * SIGMA0));
            grid[i * N + j] = val;
            sum += val;
        }
    }
    double cell_area = dx * dx;
    for (int k = 0; k < N * N; ++k) grid[k] /= (sum * cell_area);
    return grid;
}

inline void compute_laplacian(const vector<double>& C, vector<double>& lap, int N, double inv_dx2) {
    for (int i = 1; i < N - 1; ++i) {
        int row = i * N;
        for (int j = 1; j < N - 1; ++j) {
            int idx = row + j;
            lap[idx] = D * ((C[idx - 1] - 2.0 * C[idx] + C[idx + 1]) + (C[idx - N] - 2.0 * C[idx] + C[idx + N])) * inv_dx2;
        }
    }
}

bool check_euler_div(int N, double dt, int steps, double& max_val) {
    double dx = L / N, inv_dx2 = 1.0 / (dx * dx);
    vector<double> C = init_gaussian(N, dx), lap(N * N, 0.0);
    for (int s = 0; s < steps; ++s) {
        compute_laplacian(C, lap, N, inv_dx2);
        for (int i = 1; i < N - 1; ++i)
            for (int j = 1; j < N - 1; ++j)
                C[i * N + j] += dt * lap[i * N + j];
        double mid = abs(C[(N / 2) * N + (N / 2)]);
        if (!isfinite(mid) || mid > 1e6) { max_val = mid; return true; }
    }
    max_val = abs(C[(N / 2) * N + (N / 2)]);
    return false;
}

bool check_rk4_div(int N, double dt, int steps, double& max_val) {
    double dx = L / N, inv_dx2 = 1.0 / (dx * dx);
    vector<double> C = init_gaussian(N, dx);
    vector<double> k1(N*N,0), k2(N*N,0), k3(N*N,0), k4(N*N,0), tmp(N*N,0);
    for (int s = 0; s < steps; ++s) {
        compute_laplacian(C, k1, N, inv_dx2);
        for (int idx = 0; idx < N*N; ++idx) tmp[idx] = C[idx] + 0.5 * dt * k1[idx];
        compute_laplacian(tmp, k2, N, inv_dx2);
        for (int idx = 0; idx < N*N; ++idx) tmp[idx] = C[idx] + 0.5 * dt * k2[idx];
        compute_laplacian(tmp, k3, N, inv_dx2);
        for (int idx = 0; idx < N*N; ++idx) tmp[idx] = C[idx] + dt * k3[idx];
        compute_laplacian(tmp, k4, N, inv_dx2);
        for (int i = 1; i < N - 1; ++i)
            for (int j = 1; j < N - 1; ++j) {
                int idx = i * N + j;
                C[idx] += (dt / 6.0) * (k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx]);
            }
        double mid = abs(C[(N / 2) * N + (N / 2)]);
        if (!isfinite(mid) || mid > 1e6) { max_val = mid; return true; }
    }
    max_val = abs(C[(N / 2) * N + (N / 2)]);
    return false;
}

int main() {
    int N = 100;
    double dx = L / N;
    int test_steps = 500;
    ofstream out("results/stability.csv");
    out << "CFL_Number,dt,Euler_Diverged,Euler_Center_Val,RK4_Diverged,RK4_Center_Val\n";

    vector<double> cfls = {0.50, 0.80, 0.95, 1.00, 1.05, 1.15, 1.30, 1.38, 1.42, 1.50};
    for (double cfl : cfls) {
        double dt = cfl * (dx * dx) / (4.0 * D);
        double val_e = 0, val_r = 0;
        bool div_e = check_euler_div(N, dt, test_steps, val_e);
        bool div_r = check_rk4_div(N, dt, test_steps, val_r);
        cout << "[Stability CFL=" << fixed << setprecision(2) << cfl << "] "
             << "Euler: " << (div_e ? "DIVERGED" : "STABLE") << " | "
             << "RK4: " << (div_r ? "DIVERGED" : "STABLE") << "\n";
        out << fixed << setprecision(2) << cfl << "," << scientific << setprecision(6) << dt << ","
            << (div_e ? 1 : 0) << "," << val_e << "," << (div_r ? 1 : 0) << "," << val_r << "\n";
    }
    return 0;
}
