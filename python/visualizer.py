"""Top-down warehouse view: A* rail, DWA rollouts, costmap, LiDAR, EKF.

  python python/visualizer.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parent
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

try:
    import numpy as np
    import pygame
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pip install numpy pygame-ce  (see python/requirements.txt)") from exc

from amr.lidar import DynamicObstacle, HitType
from amr.occupancy_grid import CellType, OccupancyGrid
from amr.planning.astar import Path2D
from amr.sim.engine import WarehouseSim

SCALE = 36  #pixels per metre
ORIGIN = (48, 40)

RAY_STATIC = (90, 175, 220)
RAY_DYNAMIC = (240, 150, 70)
RAY_MISS = (55, 70, 85)
AGENT_HUMAN = (230, 90, 90)
AGENT_FORK = (240, 200, 70)
ROBOT = (80, 220, 140)
EKF = (240, 200, 80)
PATH_SMOOTH = (90, 230, 140)
DWA_CAND = (70, 90, 120)
DWA_BEST = (220, 240, 255)


def world_to_screen(x: float, y: float, height_m: float) -> tuple[int, int]:
    return int(ORIGIN[0] + x * SCALE), int(ORIGIN[1] + (height_m - y) * SCALE)


def numpy_surface(rgb: np.ndarray, width_m: float, height_m: float) -> pygame.Surface:
    flipped = np.flipud(rgb)
    surf = pygame.surfarray.make_surface(np.transpose(flipped, (1, 0, 2)))
    return pygame.transform.scale(surf, (int(width_m * SCALE), int(height_m * SCALE)))


def grid_surface(grid: OccupancyGrid) -> pygame.Surface:
    h, w = grid.cells.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (36, 40, 48)
    rgb[grid.cells == int(CellType.OCCUPIED)] = (88, 92, 102)
    rgb[grid.cells == int(CellType.POD)] = (70, 90, 140)
    rgb[grid.cells == int(CellType.CHARGING_PAD)] = (40, 110, 80)
    rgb[grid.cells == int(CellType.PICK_STATION)] = (130, 85, 50)
    return numpy_surface(rgb, grid.width_m, grid.height_m)


def cost_surface(cost: np.ndarray, width_m: float, height_m: float) -> pygame.Surface:
    c = np.clip(cost, 0.0, 1.0)
    h, w = c.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = (c * 210).astype(np.uint8)
    rgb[:, :, 2] = (c * 50).astype(np.uint8)
    surf = numpy_surface(rgb, width_m, height_m)
    surf.set_colorkey((0, 0, 0))
    surf.set_alpha(120)
    return surf


def draw_agent(screen, obs: DynamicObstacle, height_m: float) -> None:
    color = AGENT_FORK if obs.kind == "forklift" else AGENT_HUMAN
    p = world_to_screen(obs.x, obs.y, height_m)
    pygame.draw.circle(screen, color, p, max(3, int(obs.radius * SCALE)))
    heading = math.atan2(obs.vy, obs.vx)
    tip = world_to_screen(
        obs.x + obs.radius * 1.4 * math.cos(heading),
        obs.y + obs.radius * 1.4 * math.sin(heading),
        height_m,
    )
    pygame.draw.line(screen, (250, 250, 250), p, tip, 2)


def draw_path(screen, path: Path2D, height_m: float, color, width: int = 2) -> None:
    if len(path.waypoints) < 2:
        return
    pts = [world_to_screen(x, y, height_m) for x, y in path.waypoints]
    pygame.draw.lines(screen, color, False, pts, width)


def draw_traj(screen, traj: np.ndarray, height_m: float, color, width: int = 1) -> None:
    if traj is None or len(traj) < 2:
        return
    pts = [world_to_screen(float(p[0]), float(p[1]), height_m) for p in traj]
    pygame.draw.lines(screen, color, False, pts, width)


def run(sim: WarehouseSim) -> None:
    pygame.init()
    grid = sim.grid
    width_px = int(grid.width_m * SCALE + ORIGIN[0] + 28)
    height_px = int(grid.height_m * SCALE + ORIGIN[1] + 48)
    screen = pygame.display.set_mode((width_px, height_px))
    pygame.display.set_caption("warehouse AMR - A* + DWA/RL")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)
    floor = grid_surface(grid)

    running = True
    while running:
        dt = min(clock.tick(30) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False

        snap = sim.step(dt)
        st = snap.state
        height_m = grid.height_m

        screen.fill((18, 20, 24))
        screen.blit(floor, ORIGIN)
        screen.blit(cost_surface(sim.costmap.cost, grid.width_m, grid.height_m), ORIGIN)
        draw_path(screen, snap.path, height_m, PATH_SMOOTH, 3)
        for cand in snap.dwa.candidates:
            draw_traj(screen, cand, height_m, DWA_CAND, 1)
        draw_traj(screen, snap.dwa.best_traj, height_m, DWA_BEST, 2)

        origin_px = world_to_screen(st.x, st.y, height_m)
        ends = snap.scan.endpoints(st.x, st.y)
        for i, (hx, hy) in enumerate(ends):
            if not np.isfinite(hx):
                continue
            kind = int(snap.scan.hit_type[i])
            if kind == HitType.DYNAMIC:
                color = RAY_DYNAMIC
            elif kind == HitType.STATIC:
                color = RAY_STATIC
            else:
                color = RAY_MISS
            pygame.draw.line(screen, color, origin_px, world_to_screen(hx, hy, height_m), 1)

        for obs in snap.obstacles:
            draw_agent(screen, obs, height_m)

        pygame.draw.circle(screen, (250, 120, 80), world_to_screen(*snap.goal_xy, height_m), 6, 2)
        pygame.draw.circle(screen, ROBOT, origin_px, max(6, int(0.22 * SCALE)))
        nose = world_to_screen(
            st.x + 0.55 * math.cos(st.theta), st.y + 0.55 * math.sin(st.theta), height_m
        )
        pygame.draw.line(screen, ROBOT, origin_px, nose, 3)
        ep = world_to_screen(snap.ekf_xy[0], snap.ekf_xy[1], height_m)
        pygame.draw.line(screen, EKF, (ep[0] - 6, ep[1]), (ep[0] + 6, ep[1]), 2)
        pygame.draw.line(screen, EKF, (ep[0], ep[1] - 6), (ep[0], ep[1] + 6), 2)

        mode = snap.local_mode
        legend = (
            f"{mode} crowd={snap.crowd:.2f} v={st.v:.2f} w={st.omega:.2f}  "
            f"DWA {snap.dwa.n_valid}/{snap.dwa.n_sampled}  A* {snap.path.length_m:.1f}m  "
            f"RL kicks in on aisle traffic  esc=quit"
        )
        screen.blit(font.render(legend, True, (220, 220, 220)), (ORIGIN[0], 10))
        pygame.display.flip()

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beams", type=int, default=120)
    parser.add_argument("--humans", type=int, default=2)
    parser.add_argument("--forklifts", type=int, default=1)
    args = parser.parse_args()
    run(WarehouseSim.demo(beams=args.beams, n_humans=args.humans, n_forklifts=args.forklifts))


if __name__ == "__main__":
    main()
