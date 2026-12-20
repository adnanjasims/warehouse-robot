#include "fleet/mission_dispatcher.hpp"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

struct SweepArgs {
  int scenarios{64};
  int robots{12};
  int missions{60};
  int blockages{4};
};

SweepArgs parseArgs(int argc, char** argv) {
  SweepArgs args;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg{argv[i]};
    if (arg == "--scenarios" && i + 1 < argc) {
      args.scenarios = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--robots" && i + 1 < argc) {
      args.robots = std::max(2, std::atoi(argv[++i]));
    } else if (arg == "--missions" && i + 1 < argc) {
      args.missions = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--blockages" && i + 1 < argc) {
      args.blockages = std::max(0, std::atoi(argv[++i]));
    }
  }
  return args;
}

double percentile(std::vector<double> vals, double pct) {
  if (vals.empty()) {
    return 0.0;
  }
  std::sort(vals.begin(), vals.end());
  const double raw_idx = std::ceil((pct / 100.0) * static_cast<double>(vals.size())) - 1.0;
  const std::size_t idx = static_cast<std::size_t>(std::clamp(raw_idx, 0.0, static_cast<double>(vals.size() - 1)));
  return vals[idx];
}

}  // namespace

/**
 * Distributed-memory Monte Carlo fleet chaos sweep powered by MPI.
 *
 * Uses MPI_Bcast for shared config, MPI_Scatterv for load-balanced seed
 * distribution (handling non-divisible scenario counts), MPI_Reduce for global
 * safety/throughput aggregation, and MPI_Gatherv for fleet-wide p99 tail latency.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);

  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);

  //rank 0 parses CLI options and broadcasts to every worker rank
  int config_buf[4]{64, 12, 60, 4};
  if (rank == 0) {
    const SweepArgs args = parseArgs(argc, argv);
    config_buf[0] = args.scenarios;
    config_buf[1] = args.robots;
    config_buf[2] = args.missions;
    config_buf[3] = args.blockages;
  }
  MPI_Bcast(config_buf, 4, MPI_INT, 0, MPI_COMM_WORLD);

  const int total_scenarios = config_buf[0];
  const int robot_count = config_buf[1];
  const int mission_count = config_buf[2];
  const int blockages = config_buf[3];

  //compute uneven-safe counts and displacements for MPI_Scatterv / MPI_Gatherv
  std::vector<int> counts(static_cast<std::size_t>(world_size), 0);
  std::vector<int> displs(static_cast<std::size_t>(world_size), 0);
  const int base = total_scenarios / world_size;
  const int rem = total_scenarios % world_size;
  for (int r = 0; r < world_size; ++r) {
    counts[static_cast<std::size_t>(r)] = base + (r < rem ? 1 : 0);
    if (r > 0) {
      displs[static_cast<std::size_t>(r)] = displs[static_cast<std::size_t>(r - 1)]
                                          + counts[static_cast<std::size_t>(r - 1)];
    }
  }

  std::vector<std::uint32_t> all_seeds;
  if (rank == 0) {
    all_seeds.resize(static_cast<std::size_t>(total_scenarios));
    for (int i = 0; i < total_scenarios; ++i) {
      all_seeds[static_cast<std::size_t>(i)] = 20261219U + static_cast<std::uint32_t>(i) * 97U;
    }
  }

  const int local_n = counts[static_cast<std::size_t>(rank)];
  std::vector<std::uint32_t> local_seeds(static_cast<std::size_t>(std::max(1, local_n)), 0);

  MPI_Scatterv(
      rank == 0 ? all_seeds.data() : nullptr,
      counts.data(),
      displs.data(),
      MPI_UINT32_T,
      local_seeds.data(),
      local_n,
      MPI_UINT32_T,
      0,
      MPI_COMM_WORLD
  );

  //synchronize all ranks before timing distributed execution
  MPI_Barrier(MPI_COMM_WORLD);
  const double t0 = MPI_Wtime();

  long local_completed = 0;
  long local_requested = 0;
  long local_vertex_col = 0;
  long local_edge_col = 0;
  long local_reroutes = 0;
  double local_max_reroute_ms = 0.0;
  double local_throughput_sum = 0.0;
  double local_savings_sum = 0.0;
  std::vector<double> local_p99_plan_ms(static_cast<std::size_t>(std::max(1, local_n)), 0.0);

  for (int i = 0; i < local_n; ++i) {
    amr::FleetSimConfig cfg;
    cfg.robot_count = robot_count;
    cfg.mission_count = mission_count;
    cfg.aisle_blockages = blockages;
    cfg.max_sim_ticks = 1400;
    cfg.seed = local_seeds[static_cast<std::size_t>(i)];

    const amr::FleetMetrics m = amr::FleetSimulator::run(cfg);
    local_completed += m.missions_completed;
    local_requested += m.missions_requested;
    local_vertex_col += m.vertex_collisions;
    local_edge_col += m.edge_swap_collisions;
    local_reroutes += m.reroutes_completed;
    local_max_reroute_ms = std::max(local_max_reroute_ms, m.max_reroute_ms);
    local_throughput_sum += m.throughput_missions_per_min;
    local_savings_sum += m.assign_distance_savings_pct;
    local_p99_plan_ms[static_cast<std::size_t>(i)] = m.p99_plan_ms;
  }

  const double local_elapsed_s = MPI_Wtime() - t0;

  //aggregate global counters and worst-case latency across ranks
  long total_completed = 0;
  long total_requested = 0;
  long total_vertex_col = 0;
  long total_edge_col = 0;
  long total_reroutes = 0;
  double global_max_reroute_ms = 0.0;
  double global_throughput_sum = 0.0;
  double global_savings_sum = 0.0;
  double max_wall_s=0.0;

  MPI_Reduce(&local_completed, &total_completed, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_requested, &total_requested, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_vertex_col, &total_vertex_col, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_edge_col, &total_edge_col, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_reroutes, &total_reroutes, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_max_reroute_ms, &global_max_reroute_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_throughput_sum, &global_throughput_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_savings_sum, &global_savings_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_elapsed_s, &max_wall_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  std::vector<double> all_p99;
  if (rank == 0) {
    all_p99.resize(static_cast<std::size_t>(total_scenarios), 0.0);
  }
  MPI_Gatherv(
      local_p99_plan_ms.data(),
      local_n,
      MPI_DOUBLE,
      rank == 0 ? all_p99.data() : nullptr,
      counts.data(),
      displs.data(),
      MPI_DOUBLE,
      0,
      MPI_COMM_WORLD
  );

  int exit_code = 0;
  if (rank == 0) {
    const double avg_tp = global_throughput_sum / static_cast<double>(total_scenarios);
    const double avg_savings = global_savings_sum / static_cast<double>(total_scenarios);
    const double fleet_p99_ms = percentile(all_p99, 99.0);
    const double fleet_p50_ms = percentile(all_p99, 50.0);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "mpi_ranks: " << world_size << '\n';
    std::cout << "scenarios_completed: " << total_scenarios << '\n';
    std::cout << "missions_completed: " << total_completed << '/' << total_requested << '\n';
    std::cout << "vertex_collisions: " << total_vertex_col << '\n';
    std::cout << "edge_swap_collisions: " << total_edge_col << '\n';
    std::cout << "total_reroutes: " << total_reroutes << '\n';
    std::cout << "max_reroute_ms: " << global_max_reroute_ms << '\n';
    std::cout << "avg_throughput_missions_per_min: " << avg_tp << '\n';
    std::cout << "avg_hungarian_savings_pct: " << avg_savings << '\n';
    std::cout << "scenario_p50_plan_p99_ms: " << fleet_p50_ms << '\n';
    std::cout << "scenario_p99_plan_p99_ms: " << fleet_p99_ms << '\n';
    std::cout << "wall_elapsed_ms: " << (max_wall_s * 1000.0) << '\n';
    exit_code = (total_vertex_col == 0 && total_edge_col == 0) ? 0 : 2;
  }

  MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Finalize();
  return exit_code;
}
