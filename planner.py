import heapq
import numpy as np
import cv2


TRAVERSABILITY_COSTS = {
    0: 2.0,
    1: 1.0,
    2: 18.0,
    3: np.inf,
}


def build_cost_map(pred_mask, safety_margin=4):
    cost_map = np.zeros(pred_mask.shape, dtype=np.float32)
    for cls_id, cost in TRAVERSABILITY_COSTS.items():
        cost_map[pred_mask == cls_id] = cost

    obstacle_mask = (pred_mask == 3).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (safety_margin * 2 + 1, safety_margin * 2 + 1))
    inflated_obstacles = cv2.dilate(obstacle_mask, kernel, iterations=1)
    cost_map[inflated_obstacles == 1] = np.inf
    return cost_map


def find_safe_path(pred_mask, grid_step=4):
    h, w = pred_mask.shape
    cost_map = build_cost_map(pred_mask)

    start = (h - 12, w // 2)
    goal_row = int(h * 0.35)
    goal_col = w // 2

    best_goal = None
    best_goal_cost = np.inf
    for c in range(int(w * 0.2), int(w * 0.8), grid_step):
        if np.isfinite(cost_map[goal_row, c]):
            score = cost_map[goal_row, c] + abs(c - goal_col) * 0.15
            if score < best_goal_cost:
                best_goal_cost = score
                best_goal = (goal_row, c)

    if best_goal is None:
        return [], "NO SAFE ROUTE"

    if not np.isfinite(cost_map[start]):
        cost_map[start] = 2.0

    open_set = [(0.0, start)]
    came_from = {}
    g_score = {start: 0.0}
    neighbors = [
        (-grid_step, 0), (grid_step, 0), (0, -grid_step), (0, grid_step),
        (-grid_step, -grid_step), (-grid_step, grid_step),
        (grid_step, -grid_step), (grid_step, grid_step),
    ]

    while open_set:
        _, current = heapq.heappop(open_set)

        if abs(current[0] - best_goal[0]) <= grid_step and abs(current[1] - best_goal[1]) <= grid_step:
            path = [best_goal, current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, "ROUTE LOCKED"

        for dr, dc in neighbors:
            nr, nc = current[0] + dr, current[1] + dc
            if 0 <= nr < h and 0 <= nc < w:
                step_cost = cost_map[nr, nc]
                if not np.isfinite(step_cost):
                    continue
                dist = np.hypot(dr, dc)
                tentative_g = g_score[current] + step_cost * dist
                neighbor = (nr, nc)
                if tentative_g < g_score.get(neighbor, np.inf):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    heuristic = np.hypot(best_goal[0] - nr, best_goal[1] - nc)
                    heapq.heappush(open_set, (tentative_g + heuristic, neighbor))

    return [], "BLOCKED"


def draw_path_on_image(rgb_image, path):
    annotated = rgb_image.copy()
    if len(path) < 2:
        return annotated

    pts = np.array([(c, r) for r, c in path], dtype=np.int32)
    cv2.polylines(annotated, [pts], isClosed=False, color=(0, 255, 255), thickness=3, lineType=cv2.LINE_AA)
    cv2.circle(annotated, (path[0][1], path[0][0]), 5, (255, 255, 255), -1)
    cv2.circle(annotated, (path[-1][1], path[-1][0]), 6, (0, 255, 255), -1)
    return annotated