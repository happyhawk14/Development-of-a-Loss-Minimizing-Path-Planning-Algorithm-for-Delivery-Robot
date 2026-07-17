import json
import math
import time
import heapq
import csv
from pathlib import Path
from collections import deque

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patheffects as pe


# ============================================================
# 0. 설정값
# ============================================================

BASE_DIR = Path(r"C:\Users\User\Documents\2026_과학전람회\cost_map_v3_outputs")
IMG_NAME = "img12"

JSON_PATH = BASE_DIR / IMG_NAME / "cost_maps.json"
IMAGE_PATH = BASE_DIR / IMG_NAME / "rotated_with_grid.png"
CARGO_WEIGHTS_PATH = BASE_DIR / "cargo_weights.json"
ROUTE_CASES_PATH = BASE_DIR / "route_cases.json"

OUTPUT_DIR = BASE_DIR / IMG_NAME / "algorithm_outputs"

BLOCKED_TYPES = {"obstacle", "road", "car_road"}
HAZARD_TYPES = {"crosswalk", "tactile_block", "braille_block", "dirt_road"}

HAZARD_COST_THRESHOLD = 1.2
K_SLOPE = 0.15


# ============================================================
# 1. 파일 불러오기
# ============================================================

def to_float(value):
    if isinstance(value, str):
        if value.upper() == "INF":
            return math.inf
        return float(value)
    return float(value)


def load_costmap(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    required = ["surface_type_map", "surface_map", "slope_map", "slip_map"]

    for key in required:
        if key not in data:
            raise KeyError(f"{key}가 cost_maps.json에 없습니다.")

    return data


def load_cargo_weights(weights_path):
    with open(weights_path, "r", encoding="utf-8") as f:
        cargo_weights = json.load(f)

    for cargo_key, cargo_data in cargo_weights.items():
        if "weights" not in cargo_data:
            raise KeyError(f"{cargo_key}에 weights 항목이 없습니다.")

        required = ["distance", "surface", "slope", "slip"]

        for key in required:
            if key not in cargo_data["weights"]:
                raise KeyError(f"{cargo_key}의 weights에 {key} 항목이 없습니다.")

    return cargo_weights


def create_default_route_cases(route_cases_path):
    default_cases = {
        "img01": {
            "case1": {"start": [1, 0], "goal": [8, 19]},
            "case2": {"start": [10, 0], "goal": [9, 19]},
            "case3": {"start": [1, 19], "goal": [19, 0]}
        },
        "img02": {
            "case1": {"start": [9, 0], "goal": [19, 18]},
            "case2": {"start": [16, 0], "goal": [14, 18]},
            "case3": {"start": [5, 0], "goal": [0, 18]}
        },
        "img03": {
            "case1": {"start": [5, 0], "goal": [18, 14]},
            "case2": {"start": [8, 0], "goal": [8, 14]},
            "case3": {"start": [11, 0], "goal": [11, 14]}
        },
        "img04": {
            "case1": {"start": [2, 17], "goal": [18, 14]},
            "case2": {"start": [12, 10], "goal": [7, 14]},
            "case3": {"start": [1, 1], "goal": [11, 19]}
        },
        "img05": {
            "case1": {"start": [2, 1], "goal": [11, 19]},
            "case2": {"start": [8, 1], "goal": [11, 19]},
            "case3": {"start": [12, 1], "goal": [2, 18]}
        },
        "img06": {
            "case1": {"start": [9, 1], "goal": [13, 19]},
            "case2": {"start": [10, 1], "goal": [13, 18]},
            "case3": {"start": [12, 3], "goal": [6, 18]}
        },
        "img07": {
            "case1": {"start": [0, 9], "goal": [19, 15]},
            "case2": {"start": [6, 1], "goal": [14, 5]},
            "case3": {"start": [19, 14], "goal": [10, 5]}
        },
        "img08": {
            "case1": {"start": [16, 4], "goal": [11, 6]},
            "case2": {"start": [5, 0], "goal": [8, 15]},
            "case3": {"start": [4, 3], "goal": [8, 1]}
        },
        "img09": {
            "case1": {"start": [1, 5], "goal": [6, 19]},
            "case2": {"start": [4, 5], "goal": [19, 6]},
            "case3": {"start": [0, 5], "goal": [16, 14]}
        },
        "img10": {
            "case1": {"start": [3, 0], "goal": [11, 19]},
            "case2": {"start": [8, 0], "goal": [8, 6]},
            "case3": {"start": [11, 1], "goal": [9, 6]}
        },
        "img11": {
            "case1": {"start": [2, 3], "goal": [12, 19]},
            "case2": {"start": [5, 0], "goal": [3, 18]},
            "case3": {"start": [12, 1], "goal": [6, 8]}
        },
        "img12": {
            "case1": {"start": [2, 0], "goal": [17, 19]},
            "case2": {"start": [13, 0], "goal": [2, 19]},
            "case3": {"start": [14, 19], "goal": [16, 3]}
        }
    }

    route_cases_path.parent.mkdir(parents=True, exist_ok=True)

    with open(route_cases_path, "w", encoding="utf-8") as f:
        json.dump(default_cases, f, ensure_ascii=False, indent=2)

    print(f"route_cases.json 기본 파일 생성 완료: {route_cases_path}")


def load_route_cases(route_cases_path, img_name):
    if not route_cases_path.exists():
        create_default_route_cases(route_cases_path)

    with open(route_cases_path, "r", encoding="utf-8") as f:
        all_cases = json.load(f)

    if img_name not in all_cases:
        raise KeyError(f"{img_name}에 대한 Case 정보가 route_cases.json에 없습니다.")

    cases = []

    for i in range(1, 4):
        case_key = f"case{i}"

        if case_key not in all_cases[img_name]:
            raise KeyError(f"{img_name}의 {case_key} 정보가 없습니다.")

        case_data = all_cases[img_name][case_key]

        start = tuple(case_data["start"])
        goal = tuple(case_data["goal"])

        cases.append({
            "case_name": f"{case_key}_start_{start[0]}_{start[1]}_goal_{goal[0]}_{goal[1]}",
            "start": start,
            "goal": goal,
        })

    return cases


# ============================================================
# 2. Cost Map 구성
# ============================================================

def calculate_slope_cost(theta):
    theta = to_float(theta)

    if math.isinf(theta):
        return math.inf

    return K_SLOPE * theta


def build_component_maps(data):
    surface_type_map = data["surface_type_map"]
    surface_map = data["surface_map"]
    slope_map = data["slope_map"]
    slip_map = data["slip_map"]

    rows = len(surface_map)
    cols = len(surface_map[0])

    surface_cost_map = [[math.inf for _ in range(cols)] for _ in range(rows)]
    slope_cost_map = [[math.inf for _ in range(cols)] for _ in range(rows)]
    slip_cost_map = [[math.inf for _ in range(cols)] for _ in range(rows)]

    for r in range(rows):
        for c in range(cols):
            surface_type = surface_type_map[r][c]
            theta = to_float(slope_map[r][c])
            slope_cost = calculate_slope_cost(theta)

            if surface_type in BLOCKED_TYPES or math.isinf(theta):
                continue

            surface_cost_map[r][c] = to_float(surface_map[r][c])
            slope_cost_map[r][c] = slope_cost
            slip_cost_map[r][c] = to_float(slip_map[r][c])

    return surface_cost_map, slope_cost_map, slip_cost_map


def build_weighted_cost_map(data, weights):
    surface_cost_map, slope_cost_map, slip_cost_map = build_component_maps(data)

    rows = len(surface_cost_map)
    cols = len(surface_cost_map[0])

    weighted_cost_map = [[math.inf for _ in range(cols)] for _ in range(rows)]

    for r in range(rows):
        for c in range(cols):
            if (
                math.isinf(surface_cost_map[r][c])
                or math.isinf(slope_cost_map[r][c])
                or math.isinf(slip_cost_map[r][c])
            ):
                continue

            weighted_cost_map[r][c] = (
                weights["surface"] * surface_cost_map[r][c]
                + weights["slope"] * slope_cost_map[r][c]
                + weights["slip"] * slip_cost_map[r][c]
            )

    return weighted_cost_map, surface_cost_map, slope_cost_map, slip_cost_map


# ============================================================
# 3. 공통 경로 탐색 함수
# ============================================================

def valid_cell(cost_map, point):
    r, c = point

    return (
        0 <= r < len(cost_map)
        and 0 <= c < len(cost_map[0])
        and math.isfinite(cost_map[r][c])
    )


def neighbors_4(cost_map, point):
    r, c = point

    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nxt = (r + dr, c + dc)

        if valid_cell(cost_map, nxt):
            yield nxt


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct_path(parent, start, goal):
    if start == goal:
        return [start]

    if goal not in parent:
        return []

    path = [goal]
    cur = goal

    while cur != start:
        cur = parent[cur]
        path.append(cur)

    path.reverse()
    return path


# ============================================================
# 4. BFS / Greedy / Dijkstra / A*
# ============================================================

def bfs(cost_map, weights, start, goal):
    if not valid_cell(cost_map, start):
        raise ValueError(f"시작점 {start}은 통행 불가능한 셀입니다.")
    if not valid_cell(cost_map, goal):
        raise ValueError(f"도착점 {goal}은 통행 불가능한 셀입니다.")

    start_time = time.perf_counter()
    queue = deque([start])
    visited = {start}
    parent = {}
    expanded_nodes = 0

    while queue:
        current = queue.popleft()
        expanded_nodes += 1

        if current == goal:
            break

        for next_node in neighbors_4(cost_map, current):
            if next_node not in visited:
                visited.add(next_node)
                parent[next_node] = current
                queue.append(next_node)

    elapsed_time = time.perf_counter() - start_time
    path = reconstruct_path(parent, start, goal)
    return path, expanded_nodes, elapsed_time


def greedy_best_first(cost_map, weights, start, goal):
    if not valid_cell(cost_map, start):
        raise ValueError(f"시작점 {start}은 통행 불가능한 셀입니다.")
    if not valid_cell(cost_map, goal):
        raise ValueError(f"도착점 {goal}은 통행 불가능한 셀입니다.")

    start_time = time.perf_counter()
    open_heap = [(manhattan(start, goal), start)]
    visited = {start}
    parent = {}
    expanded_nodes = 0

    while open_heap:
        _, current = heapq.heappop(open_heap)
        expanded_nodes += 1

        if current == goal:
            break

        for next_node in neighbors_4(cost_map, current):
            if next_node not in visited:
                visited.add(next_node)
                parent[next_node] = current
                h = manhattan(next_node, goal)
                heapq.heappush(open_heap, (h, next_node))

    elapsed_time = time.perf_counter() - start_time
    path = reconstruct_path(parent, start, goal)
    return path, expanded_nodes, elapsed_time


def dijkstra(cost_map, weights, start, goal):
    if not valid_cell(cost_map, start):
        raise ValueError(f"시작점 {start}은 통행 불가능한 셀입니다.")
    if not valid_cell(cost_map, goal):
        raise ValueError(f"도착점 {goal}은 통행 불가능한 셀입니다.")

    start_time = time.perf_counter()
    open_heap = [(0.0, start)]
    g_score = {start: 0.0}
    parent = {}
    expanded_nodes = 0

    while open_heap:
        current_g, current = heapq.heappop(open_heap)

        if current_g != g_score[current]:
            continue

        expanded_nodes += 1

        if current == goal:
            break

        for next_node in neighbors_4(cost_map, current):
            nr, nc = next_node
            edge_cost = weights["distance"] + cost_map[nr][nc]
            new_g = current_g + edge_cost

            if new_g < g_score.get(next_node, math.inf):
                g_score[next_node] = new_g
                parent[next_node] = current
                heapq.heappush(open_heap, (new_g, next_node))

    elapsed_time = time.perf_counter() - start_time
    path = reconstruct_path(parent, start, goal)
    return path, expanded_nodes, elapsed_time


def astar(cost_map, weights, start, goal):
    if not valid_cell(cost_map, start):
        raise ValueError(f"시작점 {start}은 통행 불가능한 셀입니다.")
    if not valid_cell(cost_map, goal):
        raise ValueError(f"도착점 {goal}은 통행 불가능한 셀입니다.")

    start_time = time.perf_counter()

    finite_values = [v for row in cost_map for v in row if math.isfinite(v)]
    min_cell_cost = min(finite_values)
    min_step_cost = weights["distance"] + min_cell_cost

    open_heap = [(manhattan(start, goal) * min_step_cost, 0.0, start)]
    g_score = {start: 0.0}
    parent = {}
    expanded_nodes = 0

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)

        if current_g != g_score[current]:
            continue

        expanded_nodes += 1

        if current == goal:
            break

        for next_node in neighbors_4(cost_map, current):
            nr, nc = next_node
            edge_cost = weights["distance"] + cost_map[nr][nc]
            new_g = current_g + edge_cost

            if new_g < g_score.get(next_node, math.inf):
                g_score[next_node] = new_g
                parent[next_node] = current
                h = manhattan(next_node, goal) * min_step_cost
                f = new_g + h
                heapq.heappush(open_heap, (f, new_g, next_node))

    elapsed_time = time.perf_counter() - start_time
    path = reconstruct_path(parent, start, goal)
    return path, expanded_nodes, elapsed_time


# ============================================================
# 5. 평가 지표 계산
# ============================================================

def calculate_total_weighted_cost(path, cost_map, weights):
    if not path:
        return math.inf

    total = 0.0
    for r, c in path[1:]:
        total += weights["distance"] + cost_map[r][c]
    return total


def calculate_component_costs(path, surface_cost_map, slope_cost_map, slip_cost_map, weights):
    if not path:
        return {
            "distance_cost": math.inf,
            "surface_cost": math.inf,
            "slope_cost": math.inf,
            "slip_cost": math.inf,
        }

    distance_cost = 0.0
    surface_cost = 0.0
    slope_cost = 0.0
    slip_cost = 0.0

    for r, c in path[1:]:
        distance_cost += weights["distance"]
        surface_cost += weights["surface"] * surface_cost_map[r][c]
        slope_cost += weights["slope"] * slope_cost_map[r][c]
        slip_cost += weights["slip"] * slip_cost_map[r][c]

    return {
        "distance_cost": distance_cost,
        "surface_cost": surface_cost,
        "slope_cost": slope_cost,
        "slip_cost": slip_cost,
    }


def calculate_hazard_ratio(path, data, cost_map):
    if not path:
        return math.inf

    surface_type_map = data["surface_type_map"]
    hazard_count = 0

    for r, c in path:
        surface_type = surface_type_map[r][c]
        if surface_type in HAZARD_TYPES or cost_map[r][c] >= HAZARD_COST_THRESHOLD:
            hazard_count += 1

    return hazard_count / len(path)


def get_surface_type(data, point):
    r, c = point
    return data["surface_type_map"][r][c]


# ============================================================
# 6. 시각화
# ============================================================

def cell_center_to_image_xy(point, image_width, image_height, rows, cols):
    r, c = point
    cell_w = image_width / cols
    cell_h = image_height / rows
    x = (c + 0.5) * cell_w
    y = (r + 0.5) * cell_h
    return x, y


def draw_visible_path(xs, ys, label):
    plt.plot(
        xs,
        ys,
        color="red",
        linewidth=5,
        marker="o",
        markersize=6,
        markerfacecolor="red",
        markeredgecolor="orange",
        markeredgewidth=1.2,
        label=label,
        zorder=4,
        path_effects=[
            pe.Stroke(linewidth=8, foreground="orange"),
            pe.Normal()
        ]
    )


def draw_start_goal(start_x, start_y, goal_x, goal_y):
    plt.scatter(
        [start_x],
        [start_y],
        s=180,
        marker="s",
        color="lime",
        edgecolors="black",
        linewidths=1.5,
        label="Start",
        zorder=5
    )

    plt.scatter(
        [goal_x],
        [goal_y],
        s=240,
        marker="*",
        color="red",
        edgecolors="black",
        linewidths=1.5,
        label="Goal",
        zorder=5
    )


def visualize_path(
    cost_map,
    path,
    start,
    goal,
    title,
    image_path,
    output_path,
    algorithm_name,
):
    rows = len(cost_map)
    cols = len(cost_map[0])
    plt.figure(figsize=(8, 8))

    if Path(image_path).exists():
        img = mpimg.imread(image_path)
        img_h = img.shape[0]
        img_w = img.shape[1]

        plt.imshow(img)
        plt.xlim(0, img_w)
        plt.ylim(img_h, 0)

        for i in range(cols + 1):
            x = i * img_w / cols
            plt.axvline(x, linewidth=0.5, alpha=0.5, color="black")

        for i in range(rows + 1):
            y = i * img_h / rows
            plt.axhline(y, linewidth=0.5, alpha=0.5, color="black")

        if path:
            xy_points = [cell_center_to_image_xy(p, img_w, img_h, rows, cols) for p in path]
            xs = [p[0] for p in xy_points]
            ys = [p[1] for p in xy_points]
            sx, sy = cell_center_to_image_xy(start, img_w, img_h, rows, cols)
            gx, gy = cell_center_to_image_xy(goal, img_w, img_h, rows, cols)
            draw_visible_path(xs, ys, f"{algorithm_name} path")
            draw_start_goal(sx, sy, gx, gy)

    else:
        display_map = [[None if math.isinf(v) else v for v in row] for row in cost_map]
        plt.imshow(display_map)
        plt.xticks(range(cols))
        plt.yticks(range(rows))
        plt.grid(True, linewidth=0.5)

        if path:
            xs = [c for r, c in path]
            ys = [r for r, c in path]
            draw_visible_path(xs, ys, f"{algorithm_name} path")
            draw_start_goal(start[1], start[0], goal[1], goal[0])

    plt.title(title)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


# ============================================================
# 7. Case 실행 및 저장
# ============================================================

def run_case(
    algorithm_name,
    algorithm_func,
    data,
    cost_map,
    surface_cost_map,
    slope_cost_map,
    slip_cost_map,
    weights,
    cargo_key,
    cargo_name,
    case,
    output_dir,
):
    case_name = case["case_name"]
    start = case["start"]
    goal = case["goal"]

    path, expanded_nodes, elapsed_time = algorithm_func(cost_map, weights, start, goal)
    component_costs = calculate_component_costs(path, surface_cost_map, slope_cost_map, slip_cost_map, weights)
    total_cost = calculate_total_weighted_cost(path, cost_map, weights)

    result = {
        "algorithm": algorithm_name,
        "cargo_key": cargo_key,
        "cargo_name": cargo_name,
        "case": case_name,
        "start": start,
        "start_surface_type": get_surface_type(data, start),
        "goal": goal,
        "goal_surface_type": get_surface_type(data, goal),
        "path_length": len(path) - 1 if path else math.inf,
        "total_weighted_cost": total_cost,
        "distance_cost": component_costs["distance_cost"],
        "surface_cost": component_costs["surface_cost"],
        "slope_cost": component_costs["slope_cost"],
        "slip_cost": component_costs["slip_cost"],
        "expanded_nodes": expanded_nodes,
        "computation_time_sec": elapsed_time,
        "hazard_ratio": calculate_hazard_ratio(path, data, cost_map),
        "path": path,
    }

    safe_algorithm_name = algorithm_name.replace("*", "star").replace(" ", "_")
    output_image = output_dir / f"{safe_algorithm_name}_{cargo_key}_{case_name}.png"
    title = f"{algorithm_name} Path - {cargo_key} - {case_name}"

    visualize_path(
        cost_map=cost_map,
        path=path,
        start=start,
        goal=goal,
        title=title,
        image_path=IMAGE_PATH,
        output_path=output_image,
        algorithm_name=algorithm_name,
    )

    result["output_image"] = str(output_image)
    return result


def save_csv(results, output_dir, filename):
    csv_path = output_dir / filename
    fieldnames = [
        "algorithm",
        "cargo_key",
        "cargo_name",
        "case",
        "start",
        "start_surface_type",
        "goal",
        "goal_surface_type",
        "path_length",
        "total_weighted_cost",
        "distance_cost",
        "surface_cost",
        "slope_cost",
        "slip_cost",
        "expanded_nodes",
        "computation_time_sec",
        "hazard_ratio",
        "output_image",
        "path",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result)

    return csv_path


# ============================================================
# 8. 결과 표 출력
# ============================================================

def format_value(value, digits=3):
    if isinstance(value, float):
        if math.isinf(value):
            return "INF"
        return f"{value:.{digits}f}"
    return str(value)


def print_summary_table(results):
    if not results:
        print("출력할 결과가 없습니다.")
        return

    columns = [
        ("cargo_key", "Cargo", 12),
        ("case", "Case", 34),
        ("algorithm", "Algorithm", 18),
        ("path_length", "Length", 8),
        ("total_weighted_cost", "Total", 10),
        ("distance_cost", "Dist", 10),
        ("surface_cost", "Surface", 10),
        ("slope_cost", "Slope", 10),
        ("slip_cost", "Slip", 10),
        ("hazard_ratio", "Hazard", 10),
        ("expanded_nodes", "Nodes", 8),
        ("computation_time_sec", "Time(s)", 10),
    ]

    header = " | ".join(title.ljust(width) for _, title, width in columns)
    line = "-+-".join("-" * width for _, _, width in columns)

    print()
    print("=== Summary Table ===")
    print(header)
    print(line)

    for result in results:
        row = []
        for key, _, width in columns:
            value = result[key]
            if key == "computation_time_sec":
                text = format_value(value, 6)
            elif key in {
                "total_weighted_cost",
                "distance_cost",
                "surface_cost",
                "slope_cost",
                "slip_cost",
                "hazard_ratio",
            }:
                text = format_value(value, 3)
            else:
                text = str(value)
            row.append(text.ljust(width))
        print(" | ".join(row))


# ============================================================
# 9. main
# ============================================================

def main():
    print("=== BFS / Greedy / Dijkstra / A* Minimum Loss Path Comparison ===")
    print(f"Cost Map        : {JSON_PATH}")
    print(f"Image           : {IMAGE_PATH}")
    print(f"Cargo Weights   : {CARGO_WEIGHTS_PATH}")
    print(f"Route Cases     : {ROUTE_CASES_PATH}")
    print()

    data = load_costmap(JSON_PATH)
    cargo_weights = load_cargo_weights(CARGO_WEIGHTS_PATH)
    cases = load_route_cases(ROUTE_CASES_PATH, IMG_NAME)

    print("=== Route Cases ===")
    for case in cases:
        print(f"{case['case_name']}: {case['start']} -> {case['goal']}")

    algorithms = [
        ("BFS", bfs),
        ("Greedy Best First", greedy_best_first),
        ("Dijkstra", dijkstra),
        ("A*", astar),
    ]

    all_results = []

    for cargo_key, cargo in cargo_weights.items():
        cargo_name = cargo.get("name_ko", cargo_key)
        weights = cargo["weights"]

        print()
        print(f"=== Running Cargo: {cargo_key} / {cargo_name} ===")
        print(f"distance weight : {weights['distance']}")
        print(f"surface weight  : {weights['surface']}")
        print(f"slope weight    : {weights['slope']}")
        print(f"slip weight     : {weights['slip']}")

        cost_map, surface_cost_map, slope_cost_map, slip_cost_map = build_weighted_cost_map(data, weights)

        cargo_output_dir = Path(OUTPUT_DIR) / cargo_key
        cargo_output_dir.mkdir(parents=True, exist_ok=True)
        cargo_results = []

        for case in cases:
            for algorithm_name, algorithm_func in algorithms:
                try:
                    result = run_case(
                        algorithm_name=algorithm_name,
                        algorithm_func=algorithm_func,
                        data=data,
                        cost_map=cost_map,
                        surface_cost_map=surface_cost_map,
                        slope_cost_map=slope_cost_map,
                        slip_cost_map=slip_cost_map,
                        weights=weights,
                        cargo_key=cargo_key,
                        cargo_name=cargo_name,
                        case=case,
                        output_dir=cargo_output_dir,
                    )

                    cargo_results.append(result)
                    all_results.append(result)

                    print(
                        f"done: {cargo_key} / {case['case_name']} / {algorithm_name} "
                        f"| total={result['total_weighted_cost']:.3f}, "
                        f"length={result['path_length']}, "
                        f"nodes={result['expanded_nodes']}, "
                        f"time={result['computation_time_sec']:.6f}s"
                    )

                except ValueError as e:
                    print()
                    print(f"[{cargo_key} / {algorithm_name} / {case['case_name']}] failed")
                    print(e)

        cargo_csv_path = save_csv(cargo_results, cargo_output_dir, f"algorithm_results_{cargo_key}.csv")
        print(f"cargo csv saved: {cargo_csv_path}")

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_csv_path = save_csv(all_results, output_dir, "algorithm_results_all_cargo.csv")
    print_summary_table(all_results)

    print()
    print("=== All Saved ===")
    print(f"all csv file : {all_csv_path}")
    print(f"output dir   : {output_dir}")


if __name__ == "__main__":
    main()
