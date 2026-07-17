import heapq
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# ============================================================
# 1. 입력 데이터
# ============================================================

# 현재 업로드한 그림 경로
IMAGE_PATH = r"Algorithm\ex1.png"

# 각 격자 한 칸의 실제 길이 (m)
CELL_SIZE_M = 0.3

# 행, 열
ROWS = 5
COLS = 6

# 시작점, 도착점 (행, 열)
start = (0, 0)
goal = (0, 5)

# 노면별 비용
C_surface = [
    [1.00, 1.00, 1.31, 1.31, 1.00, 1.00],
    [1.31, 1.31, 1.31, 1.00, 1.00, 1.00],
    [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.98, 0.98, 0.98, 0.98, 0.98, 0.98]
]

C_slope = [
    [0.27, 0.27, 0.36, 0.36, 0.31, 0.27],
    [0.36, 0.36, 0.36, 0.31, 0.31, 0.31],
    [0.31, 0.31, 0.31, 0.31, 0.31, 0.31],
    [0.27, 0.27, 0.27, 0.27, 0.27, 0.27],
    [0.34, 0.34, 0.34, 0.34, 0.34, 0.34]
]

C_slip = [
    [1.00, 1.00, 2.00, 2.00, 1.00, 1.00],
    [2.00, 2.00, 2.00, 1.00, 1.00, 1.00],
    [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    [1.96, 1.96, 1.96, 1.96, 1.96, 1.96]
]

# 적재물 가중치 예시
weights = {
    "distance": 1.0,
    "surface": 0.35,
    "slope": 0.25,
    "slip": 0.40
}


# ============================================================
# 2. 통합 RCI Cost Map 생성
# ============================================================

def build_rci_map(C_surface, C_slope, C_slip, weights):
    rci_map = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            value = (
                weights["surface"] * C_surface[r][c]
                + weights["slope"] * C_slope[r][c]
                + weights["slip"] * C_slip[r][c]
            )
            row.append(value)
        rci_map.append(row)
    return rci_map


# ============================================================
# 3. A* 알고리즘
# ============================================================

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])  # 맨해튼 거리


def get_neighbors(pos):
    r, c = pos
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for dr, dc in directions:
        nr = r + dr
        nc = c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            yield (nr, nc)


def reconstruct_path(parent, start, goal):
    if goal == start:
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


def astar(rci_map, start, goal, weights):
    open_heap = []
    heapq.heappush(open_heap, (0, start))

    g_score = {start: 0.0}
    parent = {}
    visited = set()

    expanded_nodes = 0

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in visited:
            continue
        visited.add(current)
        expanded_nodes += 1

        if current == goal:
            break

        for nxt in get_neighbors(current):
            nr, nc = nxt

            # 이동 비용 = 거리 비용 + 도착 셀의 RCI 비용
            step_cost = weights["distance"] + rci_map[nr][nc]
            new_g = g_score[current] + step_cost

            if new_g < g_score.get(nxt, math.inf):
                g_score[nxt] = new_g
                parent[nxt] = current
                f_score = new_g + heuristic(nxt, goal)
                heapq.heappush(open_heap, (f_score, nxt))

    path = reconstruct_path(parent, start, goal)
    total_cost = g_score.get(goal, math.inf)

    return path, total_cost, expanded_nodes


# ============================================================
# 4. 이미지 위에 경로 그리기
# ============================================================

def cell_center_to_pixel(row, col, img_w, img_h):
    cell_w = img_w / COLS
    cell_h = img_h / ROWS

    x = (col + 0.5) * cell_w
    y = (row + 0.5) * cell_h
    return x, y


def draw_path_on_image(image_path, path, start, goal, rci_map, total_cost):
    img = mpimg.imread(image_path)
    img_h, img_w = img.shape[0], img.shape[1]

    plt.figure(figsize=(12, 7))
    plt.imshow(img)
    plt.xlim(0, img_w)
    plt.ylim(img_h, 0)

    # 격자선 표시
    for c in range(COLS + 1):
        x = c * img_w / COLS
        plt.axvline(x=x, color="black", linewidth=1, alpha=0.45)

    for r in range(ROWS + 1):
        y = r * img_h / ROWS
        plt.axhline(y=y, color="black", linewidth=1, alpha=0.45)

    # 셀 중심에 비용 표시
    for r in range(ROWS):
        for c in range(COLS):
            x, y = cell_center_to_pixel(r, c, img_w, img_h)
            plt.text(
                x, y,
                f"{rci_map[r][c]:.2f}",
                color="black",
                fontsize=10,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7)
            )

    # 경로 표시
    if path:
        xs, ys = [], []
        for r, c in path:
            x, y = cell_center_to_pixel(r, c, img_w, img_h)
            xs.append(x)
            ys.append(y)

        plt.plot(xs, ys, color="red", linewidth=4, marker="o", markersize=8, label="A* Path")

    # 시작점 / 도착점 표시
    sx, sy = cell_center_to_pixel(start[0], start[1], img_w, img_h)
    gx, gy = cell_center_to_pixel(goal[0], goal[1], img_w, img_h)

    plt.scatter(sx, sy, s=220, marker="s", color="blue", edgecolors="white", linewidths=2, label="Start")
    plt.scatter(gx, gy, s=320, marker="*", color="yellow", edgecolors="black", linewidths=1.5, label="Goal")

    # 경로 길이 계산
    step_count = max(len(path) - 1, 0)
    distance_m = step_count * CELL_SIZE_M

    plt.title(
        f"RCI-based A* Path Planning\n"
        f"Steps = {step_count}, Distance = {distance_m:.2f} m, Total Cost = {total_cost:.3f}"
    )

    plt.legend(loc="upper center")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# ============================================================
# 5. 실행
# ============================================================

rci_map = build_rci_map(C_surface, C_slope, C_slip, weights)
path, total_cost, expanded_nodes = astar(rci_map, start, goal, weights)

print("=== 통합 RCI Map ===")
for row in rci_map:
    print([round(v, 3) for v in row])

print("\n=== 경로 탐색 결과 ===")
print("Start:", start)
print("Goal:", goal)
print("Path:", path)
print("Step count:", len(path) - 1)
print("Distance (m):", round((len(path) - 1) * CELL_SIZE_M, 3))
print("Total cost:", round(total_cost, 3))
print("Expanded nodes:", expanded_nodes)

draw_path_on_image(IMAGE_PATH, path, start, goal, rci_map, total_cost)