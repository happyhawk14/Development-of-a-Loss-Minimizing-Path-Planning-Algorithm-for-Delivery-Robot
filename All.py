import json
import math
import time
import heapq
import csv
from pathlib import Path
from collections import deque
import matplotlib.patheffects as pe

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


# ============================================================
# 0. 설정값
# ============================================================

BASE_DIR = Path(r"C:\Users\User\Documents\2026_과학전람회\cost_map_v3_outputs")
IMG_NAME = "img01"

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
            "case1": {"start": [1, 1], "goal": [18, 18]},
            "case2": {"start": [2, 1], "goal": [4, 18]},
            "case3": {"start": [17, 5], "goal": [1, 17]}
        },
        "img02": {
            "case1": {"start": [1, 1], "goal": [18, 18]},
            "case2": {"start": [2, 2], "goal": [10, 17]},
            "case3": {"start": [17, 4], "goal": [3, 16]}
        },
        "img03": {
            "case1": {"start": [1, 1], "goal": [18, 18]},
            "case2": {"start": [3, 2], "goal": [8, 17]},
            "case3": {"start": [16, 5], "goal": [2, 15]}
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
    """
    Greedy Best First Search.

    f(n) = h(n)
    즉, 현재까지의 누적 비용 g(n)은 고려하지 않고
    목표 지점까지의 휴리스틱 거리만 기준으로 탐색한다.
    """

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

    finite_values = [
        v for row in cost_map for v in row if math.isfinite(v)
    ]

    min_cell_cost = min(finite_values)
    min_step_cost = weights["distance"] + min_cell_cost

    open_heap = [
        (manhattan(start, goal) * min_step_cost, 0.0, start)
    ]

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
            plt.axvline(x, linewidth=0.5, alpha=0.5)

        for i in range(rows + 1):
            y = i * img_h / rows
            plt.axhline(y, linewidth=0.5, alpha=0.5)

        if path:
            xy_points = [
                cell_center_to_image_xy(p, img_w, img_h, rows, cols)
                for p in path
            ]

            xs = [p[0] for p in xy_points]
            ys = [p[1] for p in xy_points]

            sx, sy = cell_center_to_image_xy(start, img_w, img_h, rows, cols)
            gx, gy = cell_center_to_image_xy(goal, img_w, img_h, rows, cols)

            plt.plot(xs, ys, linewidth=3, marker="o", markersize=4, label=f"{algorithm_name} path")
            plt.scatter([sx], [sy], s=160, marker="s", label="Start")
            plt.scatter([gx], [gy], s=220, marker="*", label="Goal")

    else:
        display_map = [
            [None if math.isinf(v) else v for v in row]
            for row in cost_map
        ]

        plt.imshow(display_map)
        plt.xticks(range(cols))
        plt.yticks(range(rows))
        plt.grid(True, linewidth=0.5)

        if path:
            xs = [c for r, c in path]
            ys = [r for r, c in path]

            plt.plot(xs, ys, linewidth=3, marker="o", markersize=4, label=f"{algorithm_name} path")
            plt.scatter([start[1]], [start[0]], s=160, marker="s", label="Start")
            plt.scatter([goal[1]], [goal[0]], s=220, marker="*", label="Goal")

    plt.title(title)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


# ============================================================
# 7. 사용자 입력
# ============================================================

def select_cargo(cargo_weights):
    print("=== 적재물 선택 ===")

    cargo_keys = list(cargo_weights.keys())

    for idx, key in enumerate(cargo_keys, start=1):
        item = cargo_weights[key]
        name = item.get("name_ko", key)
        description = item.get("description", "")
        print(f"{idx}. {name} - {description}")

    while True:
        selected = input("적재물 번호 입력: ").strip()

        if selected.isdigit():
            selected_idx = int(selected)

            if 1 <= selected_idx <= len(cargo_keys):
                cargo_key = cargo_keys[selected_idx - 1]
                cargo = cargo_weights[cargo_key]
                return cargo_key, cargo

        print("잘못된 입력입니다. 다시 입력하세요.")


# ============================================================
# 8. Case 실행 및 저장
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

    path, expanded_nodes, elapsed_time = algorithm_func(
        cost_map,
        weights,
        start,
        goal,
    )

    component_costs = calculate_component_costs(
        path,
        surface_cost_map,
        slope_cost_map,
        slip_cost_map,
        weights,
    )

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

    safe_algorithm_name = (
        algorithm_name
        .replace("*", "star")
        .replace(" ", "_")
    )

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


def print_result(result):
    print()
    print(f"[{result['algorithm']} / {result['cargo_name']} / {result['case']}]")
    print(f"출발 노드 좌표      : {result['start']}")
    print(f"출발 노드 노면 종류 : {result['start_surface_type']}")
    print(f"도착 노드 좌표      : {result['goal']}")
    print(f"도착 노드 노면 종류 : {result['goal_surface_type']}")
    print(f"경로 길이           : {result['path_length']}")
    print(f"총 가중 비용        : {result['total_weighted_cost']:.3f}")
    print(f"거리 비용           : {result['distance_cost']:.3f}")
    print(f"진동/노면 비용      : {result['surface_cost']:.3f}")
    print(f"경사 비용           : {result['slope_cost']:.3f}")
    print(f"슬립 비용           : {result['slip_cost']:.3f}")
    print(f"탐색 노드 수        : {result['expanded_nodes']}")
    print(f"계산 시간           : {result['computation_time_sec']:.6f} sec")
    print(f"위험 노면 통과율    : {result['hazard_ratio']:.3f}")
    print(f"경로 이미지         : {result['output_image']}")
    print(f"경로 좌표           : {result['path']}")


def save_csv(results, output_dir, cargo_key):
    csv_path = output_dir / f"algorithm_results_{cargo_key}.csv"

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
# 9. main
# ============================================================

def main():
    print("=== BFS / Greedy / Dijkstra / A* 최소 손실 경로 비교 ===")
    print(f"Cost Map        : {JSON_PATH}")
    print(f"Image           : {IMAGE_PATH}")
    print(f"Cargo Weights   : {CARGO_WEIGHTS_PATH}")
    print(f"Route Cases     : {ROUTE_CASES_PATH}")
    print()

    data = load_costmap(JSON_PATH)
    cargo_weights = load_cargo_weights(CARGO_WEIGHTS_PATH)
    cases = load_route_cases(ROUTE_CASES_PATH, IMG_NAME)

    cargo_key, cargo = select_cargo(cargo_weights)
    cargo_name = cargo.get("name_ko", cargo_key)
    weights = cargo["weights"]

    print()
    print("=== 선택된 적재물 가중치 ===")
    print(f"적재물          : {cargo_name}")
    print(f"거리 가중치     : {weights['distance']}")
    print(f"진동 가중치     : {weights['surface']}")
    print(f"경사 가중치     : {weights['slope']}")
    print(f"슬립 가중치     : {weights['slip']}")

    print()
    print("=== 실행 Case ===")
    for case in cases:
        print(f"{case['case_name']}: {case['start']} -> {case['goal']}")

    cost_map, surface_cost_map, slope_cost_map, slip_cost_map = build_weighted_cost_map(data, weights)

    output_dir = Path(OUTPUT_DIR) / cargo_key
    output_dir.mkdir(parents=True, exist_ok=True)

    algorithms = [
        ("BFS", bfs),
        ("Greedy Best First", greedy_best_first),
        ("Dijkstra", dijkstra),
        ("A*", astar),
    ]

    results = []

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
                    output_dir=output_dir,
                )

                results.append(result)
                print_result(result)

            except ValueError as e:
                print()
                print(f"[{algorithm_name} / {case['case_name']}] 실행 실패")
                print(e)

    csv_path = save_csv(results, output_dir, cargo_key)

    print()
    print("=== 저장 완료 ===")
    print(f"CSV 결과 파일 : {csv_path}")
    print(f"이미지 폴더   : {output_dir}")


if __name__ == "__main__":
    main()