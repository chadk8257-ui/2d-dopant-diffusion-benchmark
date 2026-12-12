#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <random>
#include <fstream>
#include <iomanip>

using namespace std;
using namespace std::chrono;

// 2D 확산 방정식 파라미터: dC/dt = D * (d^2C/dx^2 + d^2C/dy^2)
const double D = 1.0;        // 정규화된 확산 계수
const double L = 1.0;        // 시뮬레이션 영역 크기 [0, 1] x [0, 1]
const double T_FINAL = 0.002;// 목표 시뮬레이션 물리 시간
const double SIGMA0 = 0.05;  // 초기 가우스 분포 표준편차

// 1차원 평탄화된 격자에 초기 2차원 가우스 분포 생성 (총합이 1이 되도록 정규화)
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
    // 적분 총량(질량)을 1.0으로 정규화 (몬테카를로 입자 밀도와 직접 비교하기 위함)
    double cell_area = dx * dx;
    for (int k = 0; k < N * N; ++k) {
        grid[k] /= (sum * cell_area);
    }
    return grid;
}

// 라플라시안 연산 (디리클레 경계 조건: 경계 농도 = 0)
inline void compute_laplacian(const vector<double>& C, vector<double>& lap, int N, double inv_dx2) {
    for (int i = 1; i < N - 1; ++i) {
        int row = i * N;
        for (int j = 1; j < N - 1; ++j) {
            int idx = row + j;
            double d2x = C[idx - 1] - 2.0 * C[idx] + C[idx + 1];
            double d2y = C[idx - N] - 2.0 * C[idx] + C[idx + N];
            lap[idx] = D * (d2x + d2y) * inv_dx2;
        }
    }
}

// 1. 명시적 오일러 (Explicit Euler)
vector<double> run_euler(int N, double dt, int steps, bool& diverged) {
    double dx = L / N;
    double inv_dx2 = 1.0 / (dx * dx);
    vector<double> C = init_gaussian(N, dx);
    vector<double> lap(N * N, 0.0);
    diverged = false;

    for (int s = 0; s < steps; ++s) {
        compute_laplacian(C, lap, N, inv_dx2);
        for (int i = 1; i < N - 1; ++i) {
            int row = i * N;
            for (int j = 1; j < N - 1; ++j) {
                int idx = row + j;
                C[idx] += dt * lap[idx];
            }
        }
        // 발산(Overflow/NaN) 감지
        if (!isfinite(C[(N / 2) * N + (N / 2)]) || abs(C[(N / 2) * N + (N / 2)]) > 1e10) {
            diverged = true;
            return C;
        }
    }
    return C;
}

// 2. 4차 룽게-쿠타 (RK4)
vector<double> run_rk4(int N, double dt, int steps, bool& diverged) {
    double dx = L / N;
    double inv_dx2 = 1.0 / (dx * dx);
    vector<double> C = init_gaussian(N, dx);
    vector<double> k1(N * N, 0.0), k2(N * N, 0.0), k3(N * N, 0.0), k4(N * N, 0.0);
    vector<double> temp(N * N, 0.0);
    diverged = false;

    for (int s = 0; s < steps; ++s) {
        // k1
        compute_laplacian(C, k1, N, inv_dx2);
        for (int idx = 0; idx < N * N; ++idx) temp[idx] = C[idx] + 0.5 * dt * k1[idx];

        // k2
        compute_laplacian(temp, k2, N, inv_dx2);
        for (int idx = 0; idx < N * N; ++idx) temp[idx] = C[idx] + 0.5 * dt * k2[idx];

        // k3
        compute_laplacian(temp, k3, N, inv_dx2);
        for (int idx = 0; idx < N * N; ++idx) temp[idx] = C[idx] + dt * k3[idx];

        // k4
        compute_laplacian(temp, k4, N, inv_dx2);

        // 가중 평균 업데이트
        for (int i = 1; i < N - 1; ++i) {
            int row = i * N;
            for (int j = 1; j < N - 1; ++j) {
                int idx = row + j;
                C[idx] += (dt / 6.0) * (k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx]);
            }
        }
        if (!isfinite(C[(N / 2) * N + (N / 2)]) || abs(C[(N / 2) * N + (N / 2)]) > 1e10) {
            diverged = true;
            return C;
        }
    }
    return C;
}

// 3. 몬테카를로 무작위 행보 (Monte Carlo Random Walk)
vector<double> run_monte_carlo(int N, long long num_particles, int steps, double dt, unsigned int seed) {
    double dx = L / N;
    double cell_area = dx * dx;
    double step_std = sqrt(2.0 * D * dt); // 브라운 운동 표준편차 sqrt(2*D*dt)

    mt19937 gen(seed);
    normal_distribution<double> init_dist(0.5 * L, SIGMA0);
    normal_distribution<double> walk_dist(0.0, step_std);

    vector<double> grid(N * N, 0.0);

    for (long long p = 0; p < num_particles; ++p) {
        double x = init_dist(gen);
        double y = init_dist(gen);
        bool absorbed = false;

        for (int s = 0; s < steps; ++s) {
            x += walk_dist(gen);
            y += walk_dist(gen);
            // 흡수 경계 조건 (디리클레 경계 0과 동일)
            if (x <= 0.0 || x >= L || y <= 0.0 || y >= L) {
                absorbed = true;
                break;
            }
        }

        if (!absorbed) {
            int j = static_cast<int>(x / dx);
            int i = static_cast<int>(y / dx);
            if (i >= 0 && i < N && j >= 0 && j < N) {
                grid[i * N + j] += 1.0;
            }
        }
    }

    // 농도 단위로 정규화
    double norm_factor = 1.0 / (num_particles * cell_area);
    for (int k = 0; k < N * N; ++k) {
        grid[k] *= norm_factor;
    }
    return grid;
}

// RMSE(평균 제곱근 오차) 및 상대 L2 오차 계산 (RK4 Ground Truth 대비)
double compute_relative_l2_error(const vector<double>& C, const vector<double>& ref) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < C.size(); ++i) {
        double d = C[i] - ref[i];
        diff_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    return sqrt(diff_sq / ref_sq);
}

// 10회 반복 후 최댓값·최솟값 제외 평균 계산 (단위: ms)
template <typename Func>
double benchmark_trimmed_mean(Func f, int trials = 10) {
    vector<double> times;
    times.reserve(trials);
    for (int t = 0; t < trials; ++t) {
        auto start = high_resolution_clock::now();
        f(t);
        auto end = high_resolution_clock::now();
        double ms = duration<double, milli>(end - start).count();
        times.push_back(ms);
    }
    sort(times.begin(), times.end());
    double sum = accumulate(times.begin() + 1, times.end() - 1, 0.0);
    return sum / (trials - 2);
}

// 2D 격자 결과를 CSV로 저장 (히트맵 시각화용)
void save_grid_csv(const string& filename, const vector<double>& grid, int N) {
    ofstream out(filename);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            out << grid[i * N + j] << (j == N - 1 ? "" : ",");
        }
        out << "\n";
    }
}

int main() {
    cout << "=== 2D Dopant Diffusion Simulation Benchmark ===\n\n";

    // [실험 1] 격자 해상도 스케일링 (Euler vs RK4)
    ofstream grid_csv("results/grid_scaling.csv");
    grid_csv << "N,Euler_ms,RK4_ms,Euler_Rel_L2_Error\n";

    vector<int> grid_sizes = {100, 500, 1000};
    for (int N : grid_sizes) {
        double dx = L / N;
        // CFL 조건 (dt <= dx^2 / (4*D))의 0.8배를 안정 시간 간격으로 설정
        double dt = 0.8 * (dx * dx) / (4.0 * D);
        int steps = max(10, static_cast<int>(round(T_FINAL / dt)));
        double actual_dt = T_FINAL / steps;

        bool div_e = false, div_r = false;
        vector<double> res_euler, res_rk4;

        double t_euler = benchmark_trimmed_mean([&](int) {
            res_euler = run_euler(N, actual_dt, steps, div_e);
        });
        double t_rk4 = benchmark_trimmed_mean([&](int) {
            res_rk4 = run_rk4(N, actual_dt, steps, div_r);
        });

        double err_euler = compute_relative_l2_error(res_euler, res_rk4);
        cout << "[Grid N=" << N << "x" << N << ", steps=" << steps << "] "
             << "Euler: " << fixed << setprecision(3) << t_euler << " ms | "
             << "RK4: " << t_rk4 << " ms | "
             << "Euler Rel Error: " << scientific << setprecision(4) << err_euler << "\n";

        grid_csv << N << "," << fixed << setprecision(4) << t_euler << ","
                 << t_rk4 << "," << scientific << err_euler << "\n";

        // N=100일 때 2D 히트맵용 분포 데이터 저장
        if (N == 100) {
            save_grid_csv("results/heatmap_initial.csv", init_gaussian(N, dx), N);
            save_grid_csv("results/heatmap_euler.csv", res_euler, N);
            save_grid_csv("results/heatmap_rk4.csv", res_rk4, N);
        }
    }
    grid_csv.close();
    cout << "\n";

    // [실험 2] 몬테카를로 입자 수 스케일링 (N=100 기준 Ground Truth RK4와 비교)
    ofstream mc_csv("results/mc_scaling.csv");
    mc_csv << "Particles,MC_ms,MC_Rel_L2_Error\n";

    int N_mc = 100;
    double dx_mc = L / N_mc;
    double dt_ref = 0.8 * (dx_mc * dx_mc) / (4.0 * D);
    int steps_ref = static_cast<int>(round(T_FINAL / dt_ref));
    bool dummy_div = false;
    vector<double> gt_rk4 = run_rk4(N_mc, T_FINAL / steps_ref, steps_ref, dummy_div);

    // 몬테카를로는 시간 간격 제약이 없으므로 20 스텝으로 목표 시간 도달
    int mc_steps = 20;
    double mc_dt = T_FINAL / mc_steps;

    vector<long long> particle_counts = {10000, 100000, 1000000, 10000000};
    for (long long P : particle_counts) {
        vector<double> res_mc;
        double t_mc = benchmark_trimmed_mean([&](int trial) {
            res_mc = run_monte_carlo(N_mc, P, mc_steps, mc_dt, 42 + trial);
        });
        double err_mc = compute_relative_l2_error(res_mc, gt_rk4);

        cout << "[Monte Carlo P=" << P << "] "
             << "Time: " << fixed << setprecision(3) << t_mc << " ms | "
             << "Rel Error vs RK4: " << scientific << setprecision(4) << err_mc << "\n";

        mc_csv << P << "," << fixed << setprecision(4) << t_mc << ","
               << scientific << err_mc << "\n";

        if (P == 1000000) {
            save_grid_csv("results/heatmap_mc.csv", res_mc, N_mc);
        }
    }
    mc_csv.close();
    cout << "\n";

    // [실험 3] 수치적 안정성: dt 증가(CFL 수 변화)에 따른 발산 임계점 비교 (N=100)
    ofstream stab_csv("results/stability.csv");
    stab_csv << "CFL_Number,dt,Euler_Diverged,Euler_Error,RK4_Diverged,RK4_Error\n";

    int N_stab = 100;
    double dx_stab = L / N_stab;
    // 이론적 2D 오일러 한계: dt_max = dx^2 / (4*D) -> CFL = 4*D*dt / dx^2 = 1.0
    vector<double> cfl_values = {0.5, 0.8, 1.0, 1.05, 1.2, 1.4, 1.5, 1.6};
    for (double cfl : cfl_values) {
        double dt_test = cfl * (dx_stab * dx_stab) / (4.0 * D);
        int steps_test = max(1, static_cast<int>(round(T_FINAL / dt_test)));
        double actual_dt = T_FINAL / steps_test;

        bool div_e = false, div_r = false;
        vector<double> out_e = run_euler(N_stab, actual_dt, steps_test, div_e);
        vector<double> out_r = run_rk4(N_stab, actual_dt, steps_test, div_r);

        double err_e = div_e ? -1.0 : compute_relative_l2_error(out_e, gt_rk4);
        double err_r = div_r ? -1.0 : compute_relative_l2_error(out_r, gt_rk4);

        cout << "[Stability CFL=" << fixed << setprecision(2) << cfl << "] "
             << "Euler: " << (div_e ? "DIVERGED" : "STABLE") << " | "
             << "RK4: " << (div_r ? "DIVERGED" : "STABLE") << "\n";

        stab_csv << fixed << setprecision(2) << cfl << ","
                 << scientific << setprecision(6) << actual_dt << ","
                 << (div_e ? 1 : 0) << "," << err_e << ","
                 << (div_r ? 1 : 0) << "," << err_r << "\n";
    }
    stab_csv.close();

    cout << "\nAll experiments completed. CSV files saved in results/.\n";
    return 0;
}
