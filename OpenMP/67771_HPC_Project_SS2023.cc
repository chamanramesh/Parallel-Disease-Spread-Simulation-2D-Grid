// sir_omp_opt_with_output.cpp
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <string>
#include <omp.h>

// Cell states
enum State : int { SUSCEPTIBLE = 0, INFECTED = 1, RECOVERED = 2 };

struct Cell { State state; int immune; };

// Writes the grid to a text file for verification
void write_step(const std::vector<Cell>& grid, size_t N,
                int step, const std::string& folder) {
    std::ofstream fout;
    fout.open(folder + "/step_" + std::to_string(step) + ".txt");
    if (!fout) {
        std::cerr << "Error: cannot open file for writing step " << step << "\n";
        return;
    }
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            fout << static_cast<int>(grid[i * N + j].state)
                 << (j + 1 < N ? ' ' : '\n');
        }
    }
    fout.close();
}

int main(int argc, char* argv[]) {
    if (argc < 7 || argc > 8) {
        std::cerr << "Usage: " << argv[0]
                  << " N T p_inf p_rec t_immunity init_inf [--no-output]\n";
        return 1;
    }

    const size_t N        = std::stoull(argv[1]);
    const int    T        = std::stoi(argv[2]);
    const double p_inf    = std::stod(argv[3]);
    const double p_rec    = std::stod(argv[4]);
    const int    t_imm    = std::stoi(argv[5]);
    const int    init_inf = std::stoi(argv[6]);
    const bool   do_output= (argc == 7 || std::string(argv[7]) != "--no-output");
    const std::string out_folder = "output"; // default or could be parameterized

    const size_t total = N * N;
    std::vector<Cell> grid(total), nextg(total);

    // Precompute neighbor offsets (wraparound)
    std::vector<int> offs;
    offs.reserve(8);
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            if (di || dj) offs.push_back(di * N + dj);
        }
    }

    int nthreads = omp_get_max_threads();
    std::vector<std::mt19937_64> rngs(nthreads);
    for (int t = 0; t < nthreads; ++t)
        rngs[t].seed(std::random_device{}() ^ (t << 16));
    std::uniform_real_distribution<double> base_dist(0.0, 1.0);
    std::vector<std::uniform_real_distribution<double>> dists(
        nthreads, base_dist);

    // Initialize grid and initial infections
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& rng = rngs[tid];
        #pragma omp for schedule(static)
        for (size_t i = 0; i < total; ++i) {
            grid[i] = {SUSCEPTIBLE, 0};
        }
        #pragma omp single
        {
            std::uniform_int_distribution<size_t> idist(0, total - 1);
            int placed = 0;
            while (placed < init_inf) {
                size_t idx = idist(rngs[0]);
                if (grid[idx].state == SUSCEPTIBLE) {
                    grid[idx].state = INFECTED;
                    ++placed;
                }
            }
        }
    }

    // Write initial state
    if (do_output) write_step(grid, N, 0, out_folder);

    // Time the simulation (excluding I/O)
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t = 1; t <= T; ++t) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& rng = rngs[tid];
            auto& prd = dists[tid];
            #pragma omp for schedule(static)
            for (size_t idx = 0; idx < total; ++idx) {
                Cell c = grid[idx];
                Cell& nc = nextg[idx] = c;

                if (c.state == SUSCEPTIBLE) {
                    bool inf = false;
                    for (int k = 0; k < 8 && !inf; ++k) {
                        size_t nidx = (idx + offs[k] + total) % total;
                        if (grid[nidx].state == INFECTED) inf = true;
                    }
                    if (inf && prd(rng) < p_inf) {
                        nc.state = INFECTED;
                        nc.immune = 0;
                    }
                } else if (c.state == INFECTED) {
                    if (prd(rng) < p_rec) {
                        nc.state = RECOVERED;
                        nc.immune = t_imm;
                    }
                } else { // RECOVERED
                    if (c.immune > 0) nc.immune = c.immune - 1;
                    if (nc.immune == 0) nc.state = SUSCEPTIBLE;
                }
            }
        }
        grid.swap(nextg);
        if (do_output) write_step(grid, N, t, out_folder);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> dt = t1 - t0;

    std::cout << "Simulated " << T << " steps in "
              << dt.count() << " s on " << nthreads << " threads.\n";
    return 0;
}
