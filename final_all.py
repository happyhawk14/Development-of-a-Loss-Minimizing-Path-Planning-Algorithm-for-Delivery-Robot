import json
import math
import time
import heapq
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patheffects as pe

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ============================================================
# 0. 설정값
# ============================================================

BASE_DIR = Path(r"C:\Users\User\Documents\2026_과학전람회\cost_map_v3_outputs")

IMG_NAMES = [f"img{i:02d}" for i in range(1, 13)]

CARGO_WEIGHTS_PATH = BASE_DIR / "cargo_weights.json"
ROUTE_CASES_PATH = BASE_DIR / "route_cases.json"

TOTAL_OUTPUT_DIR = BASE_DIR / "hybrid_all_images_outputs"

BLOCKED_TYPES = {"obstacle", "road", "car_road"}
HAZARD_TYPES = {"crosswalk", "tactile_block", "braille_block", "dirt_road"}

HAZARD_COST_THRESHOLD = 1.2
K_SLOPE = 0.15

HYBRID_LEVEL = 8
ASTAR_FILTER_TOP_K = 3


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
            "case_name": case_key,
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
# 3. 공통 경로 함수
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


def get_min_step_cost(cost_map, weights):
    finite_values = [v for row in cost_map for v in row if math.isfinite(v)]

    if not finite_values:
        raise ValueError("통행 가능한 셀이 없습니다.")

    min_cell_cost = min(finite_values)

    return weights["distance"] + min_cell_cost


# ============================================================
# 4. A* + Dijkstra 하이브리드 알고리즘
# ============================================================

def hybrid_astar_dijkstra(
    cost_map,
    weights,
    start,
    goal,
    level_limit=HYBRID_LEVEL,
    astar_filter_top_k=ASTAR_FILTER_TOP_K,
):
    if not valid_cell(cost_map, start):
        raise ValueError(f"시작점 {start}은 통행 불가능한 셀입니다.")

    if not valid_cell(cost_map, goal):
        raise ValueError(f"도착점 {goal}은 통행 불가능한 셀입니다.")

    start_time = time.perf_counter()

    min_step_cost = get_min_step_cost(cost_map, weights)

    def heuristic(node):
        return manhattan(node, goal) * min_step_cost

    do_heap = [(0.0, start)]
    g_score = {start: 0.0}
    level_score = {start: 0}
    parent = {}
    closed = set()

    expanded_nodes = 0
    transition_count = 0
    max_open_size = 1

    while do_heap:
        current_g, current = heapq.heappop(do_heap)

        if current in closed:
            continue

        if current_g != g_score.get(current, math.inf):
            continue

        closed.add(current)
        expanded_nodes += 1

        if current == goal:
            break

        current_level = level_score.get(current, 0)

        if current_level >= level_limit and do_heap:
            ao_candidates = []

            while do_heap:
                node_g, node = heapq.heappop(do_heap)

                if node in closed:
                    continue

                if node_g != g_score.get(node, math.inf):
                    continue

                f = node_g + heuristic(node)
                heapq.heappush(ao_candidates, (f, node_g, node))

            selected = []

            for _ in range(min(astar_filter_top_k, len(ao_candidates))):
                _, selected_g, selected_node = heapq.heappop(ao_candidates)
                selected.append((selected_g, selected_node))

            do_heap = []

            for selected_g, selected_node in selected:
                level_score[selected_node] = 0
                heapq.heappush(do_heap, (selected_g, selected_node))

            transition_count += 1
            max_open_size = max(max_open_size, len(do_heap))

            continue

        for next_node in neighbors_4(cost_map, current):
            if next_node in closed:
                continue

            nr, nc = next_node
            edge_cost = weights["distance"] + cost_map[nr][nc]
            new_g = current_g + edge_cost

            if new_g < g_score.get(next_node, math.inf):
                g_score[next_node] = new_g
                parent[next_node] = current
                level_score[next_node] = current_level + 1
                heapq.heappush(do_heap, (new_g, next_node))

        max_open_size = max(max_open_size, len(do_heap))

    elapsed_time = time.perf_counter() - start_time
    path = reconstruct_path(parent, start, goal)

    extra_info = {
        "level_limit": level_limit,
        "astar_filter_top_k": astar_filter_top_k,
        "transition_count": transition_count,
        "max_open_size": max_open_size,
    }

    return path, expanded_nodes, elapsed_time, extra_info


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
        color="lime",
        linewidth=5,
        marker="o",
        markersize=6,
        markerfacecolor="lime",
        markeredgecolor="cyan",
        markeredgewidth=1.2,
        label=label,
        zorder=4,
        path_effects=[
            pe.Stroke(linewidth=8, foreground="cyan"),
            pe.Normal()
        ]
    )


def draw_start_goal(start_x, start_y, goal_x, goal_y):
    plt.scatter(
        [start_x],
        [start_y],
        s=180,
        marker="s",
        color="dodgerblue",
        edgecolors="black",
        linewidths=1.5,
        label="Start",
        zorder=5
    )

    plt.scatter(
        [goal_x],
        [goal_y],
        s=400,
        marker="*",
        color="r",
        edgecolors="r",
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
            xy_points = [
                cell_center_to_image_xy(p, img_w, img_h, rows, cols)
                for p in path
            ]

            xs = [p[0] for p in xy_points]
            ys = [p[1] for p in xy_points]

            sx, sy = cell_center_to_image_xy(start, img_w, img_h, rows, cols)
            gx, gy = cell_center_to_image_xy(goal, img_w, img_h, rows, cols)

            draw_visible_path(xs, ys, "Hybrid A*-Dijkstra Path")
            draw_start_goal(sx, sy, gx, gy)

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

            draw_visible_path(xs, ys, "Hybrid A*-Dijkstra Path")
            draw_start_goal(start[1], start[0], goal[1], goal[0])

    plt.title(title)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


# ============================================================
# 7. Case 실행
# ============================================================

def run_case(
    img_name,
    image_path,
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

    path, expanded_nodes, elapsed_time, extra_info = hybrid_astar_dijkstra(
        cost_map=cost_map,
        weights=weights,
        start=start,
        goal=goal,
        level_limit=HYBRID_LEVEL,
        astar_filter_top_k=ASTAR_FILTER_TOP_K,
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
        "img_name": img_name,
        "algorithm": f"Hybrid_Astar_Dijkstra_L{HYBRID_LEVEL}_K{ASTAR_FILTER_TOP_K}",
        "cargo_key": cargo_key,
        "cargo_name": cargo_name,
        "case": case_name,
        "start": str(start),
        "start_surface_type": get_surface_type(data, start),
        "goal": str(goal),
        "goal_surface_type": get_surface_type(data, goal),
        "path_length": len(path) - 1 if path else math.inf,
        "total_weighted_cost": total_cost,
        "distance_cost": component_costs["distance_cost"],
        "surface_cost": component_costs["surface_cost"],
        "slope_cost": component_costs["slope_cost"],
        "slip_cost": component_costs["slip_cost"],
        "hazard_ratio": calculate_hazard_ratio(path, data, cost_map),
        "expanded_nodes": expanded_nodes,
        "computation_time_sec": elapsed_time,
        "level_limit": extra_info["level_limit"],
        "astar_filter_top_k": extra_info["astar_filter_top_k"],
        "transition_count": extra_info["transition_count"],
        "max_open_size": extra_info["max_open_size"],
        "path": str(path),
    }

    output_image = output_dir / f"{img_name}_hybrid_L{HYBRID_LEVEL}_K{ASTAR_FILTER_TOP_K}_{cargo_key}_{case_name}.png"

    title = (
        f"{img_name} Hybrid A*-Dijkstra "
        f"- {cargo_key} - {case_name} - L{HYBRID_LEVEL} K{ASTAR_FILTER_TOP_K}"
    )

    visualize_path(
        cost_map=cost_map,
        path=path,
        start=start,
        goal=goal,
        title=title,
        image_path=image_path,
        output_path=output_image,
    )

    result["output_image"] = str(output_image)

    return result


# ============================================================
# 8. CSV / Excel 저장
# ============================================================

FIELDNAMES = [
    "img_name",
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
    "hazard_ratio",
    "expanded_nodes",
    "computation_time_sec",
    "level_limit",
    "astar_filter_top_k",
    "transition_count",
    "max_open_size",
    "output_image",
    "path",
]


def save_csv(results, output_dir, filename):
    csv_path = output_dir / filename

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for result in results:
            writer.writerow(result)

    return csv_path


def make_summary_rows(results):
    groups = {}

    for r in results:
        key = (r["img_name"], r["cargo_key"], r["cargo_name"])

        if key not in groups:
            groups[key] = []

        groups[key].append(r)

    summary_rows = []

    for (img_name, cargo_key, cargo_name), rows in sorted(groups.items()):
        summary_rows.append({
            "img_name": img_name,
            "cargo_key": cargo_key,
            "cargo_name": cargo_name,
            "case_count": len(rows),
            "avg_path_length": mean([r["path_length"] for r in rows]),
            "avg_total_weighted_cost": mean([r["total_weighted_cost"] for r in rows]),
            "avg_distance_cost": mean([r["distance_cost"] for r in rows]),
            "avg_surface_cost": mean([r["surface_cost"] for r in rows]),
            "avg_slope_cost": mean([r["slope_cost"] for r in rows]),
            "avg_slip_cost": mean([r["slip_cost"] for r in rows]),
            "avg_hazard_ratio": mean([r["hazard_ratio"] for r in rows]),
            "avg_expanded_nodes": mean([r["expanded_nodes"] for r in rows]),
            "avg_computation_time_sec": mean([r["computation_time_sec"] for r in rows]),
            "avg_transition_count": mean([r["transition_count"] for r in rows]),
            "avg_max_open_size": mean([r["max_open_size"] for r in rows]),
        })

    return summary_rows


def style_worksheet(ws):
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="D9E2F3")

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = Border(top=thin, left=thin, right=thin, bottom=thin)

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="center")
            cell.border = Border(top=thin, left=thin, right=thin, bottom=thin)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for col in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col)
        max_len = 0

        for cell in ws[col_letter]:
            text = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(text))

        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 10), 45)


def append_table(ws, rows, headers):
    ws.append(headers)

    for r in rows:
        ws.append([r.get(h, "") for h in headers])


def save_excel(all_results, output_dir):
    xlsx_path = output_dir / f"hybrid_results_all_img01_to_img12_L{HYBRID_LEVEL}_K{ASTAR_FILTER_TOP_K}.xlsx"

    wb = Workbook()

    ws_all = wb.active
    ws_all.title = "all_results"
    append_table(ws_all, all_results, FIELDNAMES)
    style_worksheet(ws_all)

    summary_rows = make_summary_rows(all_results)
    summary_headers = [
        "img_name",
        "cargo_key",
        "cargo_name",
        "case_count",
        "avg_path_length",
        "avg_total_weighted_cost",
        "avg_distance_cost",
        "avg_surface_cost",
        "avg_slope_cost",
        "avg_slip_cost",
        "avg_hazard_ratio",
        "avg_expanded_nodes",
        "avg_computation_time_sec",
        "avg_transition_count",
        "avg_max_open_size",
    ]

    ws_summary = wb.create_sheet("summary_by_image_cargo")
    append_table(ws_summary, summary_rows, summary_headers)
    style_worksheet(ws_summary)

    config_rows = [
        {"setting": "HYBRID_LEVEL", "value": HYBRID_LEVEL},
        {"setting": "ASTAR_FILTER_TOP_K", "value": ASTAR_FILTER_TOP_K},
        {"setting": "HAZARD_COST_THRESHOLD", "value": HAZARD_COST_THRESHOLD},
        {"setting": "K_SLOPE", "value": K_SLOPE},
        {"setting": "image_range", "value": "img01~img12"},
    ]

    ws_config = wb.create_sheet("config")
    append_table(ws_config, config_rows, ["setting", "value"])
    style_worksheet(ws_config)

    wb.save(xlsx_path)

    return xlsx_path


# ============================================================
# 9. 결과 출력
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

    summary_rows = make_summary_rows(results)

    print()
    print("=== Summary by Image and Cargo ===")
    print("img | cargo | cases | avg_total | avg_hazard | avg_nodes | avg_time")

    for r in summary_rows:
        print(
            f"{r['img_name']} | "
            f"{r['cargo_key']} | "
            f"{r['case_count']} | "
            f"{r['avg_total_weighted_cost']:.3f} | "
            f"{r['avg_hazard_ratio']:.3f} | "
            f"{r['avg_expanded_nodes']:.2f} | "
            f"{r['avg_computation_time_sec']:.6f}"
        )


# ============================================================
# 10. main
# ============================================================

def main():
    print("=== RCI-based Hybrid A*-Dijkstra Path Planning: img01~img12 batch ===")
    print(f"Base Dir        : {BASE_DIR}")
    print(f"Cargo Weights   : {CARGO_WEIGHTS_PATH}")
    print(f"Route Cases     : {ROUTE_CASES_PATH}")
    print(f"Total Output Dir: {TOTAL_OUTPUT_DIR}")
    print(f"Hybrid Level    : {HYBRID_LEVEL}")
    print(f"A* Filter Top-K : {ASTAR_FILTER_TOP_K}")
    print()

    TOTAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cargo_weights = load_cargo_weights(CARGO_WEIGHTS_PATH)

    all_results = []
    failed_cases = []

    for img_name in IMG_NAMES:
        print()
        print(f"==============================")
        print(f"Running {img_name}")
        print(f"==============================")

        json_path = BASE_DIR / img_name / "cost_maps.json"
        image_path = BASE_DIR / img_name / "rotated_with_grid.png"
        image_output_dir = TOTAL_OUTPUT_DIR / img_name
        image_output_dir.mkdir(parents=True, exist_ok=True)

        if not json_path.exists():
            print(f"[SKIP] {json_path} 없음")
            failed_cases.append({
                "img_name": img_name,
                "cargo_key": "",
                "case": "",
                "reason": f"cost_maps.json 없음: {json_path}",
            })
            continue

        try:
            data = load_costmap(json_path)
            cases = load_route_cases(ROUTE_CASES_PATH, img_name)

        except Exception as e:
            print(f"[SKIP] {img_name} 로딩 실패: {e}")
            failed_cases.append({
                "img_name": img_name,
                "cargo_key": "",
                "case": "",
                "reason": str(e),
            })
            continue

        for case in cases:
            print(f"{case['case_name']}: {case['start']} -> {case['goal']}")

        image_results = []

        for cargo_key, cargo in cargo_weights.items():
            cargo_name = cargo.get("name_ko", cargo_key)
            weights = cargo["weights"]

            print()
            print(f"--- Cargo: {cargo_key} / {cargo_name} ---")

            try:
                cost_map, surface_cost_map, slope_cost_map, slip_cost_map = build_weighted_cost_map(
                    data,
                    weights,
                )

            except Exception as e:
                print(f"[FAILED] {img_name} / {cargo_key} cost map 생성 실패: {e}")
                failed_cases.append({
                    "img_name": img_name,
                    "cargo_key": cargo_key,
                    "case": "",
                    "reason": str(e),
                })
                continue

            cargo_output_dir = image_output_dir / cargo_key
            cargo_output_dir.mkdir(parents=True, exist_ok=True)

            cargo_results = []

            for case in cases:
                try:
                    result = run_case(
                        img_name=img_name,
                        image_path=image_path,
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
                    image_results.append(result)
                    all_results.append(result)

                    print(
                        f"done: {img_name} / {cargo_key} / {case['case_name']} "
                        f"| total={result['total_weighted_cost']:.3f}, "
                        f"length={result['path_length']}, "
                        f"hazard={result['hazard_ratio']:.3f}, "
                        f"nodes={result['expanded_nodes']}, "
                        f"time={result['computation_time_sec']:.6f}s, "
                        f"switch={result['transition_count']}"
                    )

                except Exception as e:
                    print(f"[FAILED] {img_name} / {cargo_key} / {case['case_name']}: {e}")
                    failed_cases.append({
                        "img_name": img_name,
                        "cargo_key": cargo_key,
                        "case": case["case_name"],
                        "reason": str(e),
                    })

            if cargo_results:
                save_csv(
                    cargo_results,
                    cargo_output_dir,
                    f"hybrid_results_{img_name}_{cargo_key}.csv",
                )

        if image_results:
            save_csv(
                image_results,
                image_output_dir,
                f"hybrid_results_{img_name}_all_cargo.csv",
            )

    if all_results:
        all_csv_path = save_csv(
            all_results,
            TOTAL_OUTPUT_DIR,
            f"hybrid_results_all_img01_to_img12_L{HYBRID_LEVEL}_K{ASTAR_FILTER_TOP_K}.csv",
        )

        all_excel_path = save_excel(all_results, TOTAL_OUTPUT_DIR)

        print_summary_table(all_results)

        print()
        print("=== All Saved ===")
        print(f"all csv file  : {all_csv_path}")
        print(f"all excel file: {all_excel_path}")
        print(f"output dir    : {TOTAL_OUTPUT_DIR}")

    else:
        print("저장할 성공 결과가 없습니다.")

    if failed_cases:
        failed_csv = TOTAL_OUTPUT_DIR / "failed_cases.csv"

        with open(failed_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["img_name", "cargo_key", "case", "reason"],
            )
            writer.writeheader()
            writer.writerows(failed_cases)

        print()
        print(f"failed cases saved: {failed_csv}")


if __name__ == "__main__":
    main()