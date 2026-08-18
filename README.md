# Warehouse AMR Engine

Warehouse robot simulator: map, lidar, path planning, local avoidance, and a learned policy for crowded aisles.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r python/requirements.txt
```

## Run

```bash
python python/visualizer.py
```

Esc or Q to quit.

## Tests

```bash
python -m unittest discover -s python/tests -t python
```

## C++ (optional)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```
