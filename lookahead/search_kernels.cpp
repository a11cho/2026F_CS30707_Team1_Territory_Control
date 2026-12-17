#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {
constexpr int slots = 3;
constexpr int action_count = 9;
constexpr int joint_count = action_count * action_count * action_count;
constexpr int attack_start = 5;
constexpr int dr[] = {-1, 1, 0, 0};
constexpr int dc[] = {0, 0, -1, 1};

struct Cell {
    int row;
    int col;

    bool operator==(const Cell& other) const {
        return row == other.row && col == other.col;
    }

    int distance(const Cell& other) const {
        return std::abs(row - other.row) + std::abs(col - other.col);
    }
};

Cell cell_at(const int64_t* data, int i) {
    return {static_cast<int>(data[2 * i]), static_cast<int>(data[2 * i + 1])};
}

bool in_bounds(Cell cell, int h, int w) {
    return cell.row >= 0 && cell.row < h && cell.col >= 0 && cell.col < w;
}

int clamp_index(Cell cell, int h, int w) {
    return std::clamp(cell.row, 0, h - 1) * w + std::clamp(cell.col, 0, w - 1);
}

std::array<int, slots> joint_actions(int joint) {
    return {joint / (action_count * action_count), (joint / action_count) % action_count,
            joint % action_count};
}

bool move(int action) {
    return action > 0 && action < attack_start;
}

bool strike(int action) {
    return action >= attack_start;
}

void distances(const uint8_t* owner, int h, int w, int team, int32_t* result) {
    std::fill(result, result + h * w, -1);
    std::vector<int> queue;
    queue.reserve(h * w);
    for (int pos = 0; pos < h * w; ++pos) {
        if (owner[pos] != team) {
            continue;
        }
        for (int k = 0; k < 4; ++k) {
            Cell edge{pos / w + dr[k], pos % w + dc[k]};
            if (in_bounds(edge, h, w) && owner[edge.row * w + edge.col] != team) {
                result[pos] = 0;
                queue.push_back(pos);
                break;
            }
        }
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        int pos = queue[head];
        for (int k = 0; k < 4; ++k) {
            Cell edge{pos / w + dr[k], pos % w + dc[k]};
            if (in_bounds(edge, h, w)) {
                int next = edge.row * w + edge.col;
                if (owner[next] == team && result[next] < 0) {
                    result[next] = result[pos] + 1;
                    queue.push_back(next);
                }
            }
        }
    }
}
}

extern "C" void frontier_distances(const uint8_t* owner, int h, int w, int team,
                                   int32_t* result) {
    distances(owner, h, w, team, result);
}

extern "C" void joint_choices(const uint8_t* board, int h, int w, const int64_t* positions,
                              const uint8_t* ready, const uint8_t* masks,
                              const int64_t* targets, uint8_t* legal, uint8_t* entry) {
    int threats[slots] = {};
    std::vector<uint8_t> safe(h * w);
    for (int i = 0; i < h * w; ++i) {
        safe[i] = board[i] == 1;
    }
    for (int s = slots; s < 2 * slots; ++s) {
        const Cell enemy = cell_at(positions, s);
        for (int i = 0; i < slots; ++i) {
            threats[i] += ready[s] && enemy.distance(cell_at(positions, i)) == 1;
        }
        if (enemy.row >= 0) {
            for (int k = 0; k < 4; ++k) {
                Cell edge{enemy.row + dr[k], enemy.col + dc[k]};
                if (in_bounds(edge, h, w)) {
                    safe[edge.row * w + edge.col] = 0;
                }
            }
        }
    }
    for (int j = 0; j < joint_count; ++j) {
        const auto actions = joint_actions(j);
        legal[j] = 0;
        std::fill(entry + j * slots, entry + j * slots + slots, 0);
        if (!masks[actions[0]] || !masks[action_count + actions[1]]
            || !masks[2 * action_count + actions[2]]) {
            continue;
        }
        Cell goal[slots] = {cell_at(targets, j * slots), cell_at(targets, j * slots + 1),
                            cell_at(targets, j * slots + 2)};
        bool collision = false;
        for (int i = 0; i < slots; ++i) {
            for (int k = i + 1; k < slots; ++k) {
                collision |= move(actions[i]) && move(actions[k])
                    && (goal[i] == goal[k] || (goal[i] == cell_at(positions, k)
                                               && goal[k] == cell_at(positions, i)));
            }
        }
        if (collision) {
            continue;
        }
        legal[j] = 1;
        bool covered[slots];
        for (int i = 0; i < slots; ++i) {
            int cover = 0;
            for (int k = 0; k < slots; ++k) {
                cover += strike(actions[k]) && goal[k] == cell_at(positions, i);
            }
            covered[i] = cover >= threats[i];
        }
        for (int i = 0; i < slots; ++i) {
            if (!move(actions[i]) || !safe[clamp_index(goal[i], h, w)] || !covered[i]) {
                continue;
            }
            int count = 0;
            bool protected_capturer = false;
            for (int k = 0; k < slots; ++k) {
                if (strike(actions[k]) && goal[k] == goal[i]) {
                    ++count;
                    protected_capturer |= covered[k];
                }
            }
            entry[j * slots + i] = count == 1 && protected_capturer;
        }
    }
}

extern "C" void candidate_counts(const uint8_t* board, int h, int w, const int64_t* positions,
                                 const uint8_t* ready, const int64_t* targets,
                                 const int64_t* candidates, int n, int32_t* output) {
    std::vector<uint8_t> owner(h * w);
    std::vector<int32_t> distance(h * w);
    std::vector<int> threats(h * w, 0);
    for (int i = 0; i < h * w; ++i) {
        owner[i] = board[i] == 1 || board[i] >= 5;
    }
    distances(owner.data(), h, w, 0, distance.data());
    for (auto& value : distance) {
        if (value < 0) {
            value = h + w;
        }
    }
    for (int s = slots; s < 2 * slots; ++s) {
        if (ready[s]) {
            const auto position = cell_at(positions, s);
            for (int k = 0; k < 4; ++k) {
                Cell edge{position.row + dr[k], position.col + dc[k]};
                if (in_bounds(edge, h, w)) {
                    ++threats[edge.row * w + edge.col];
                }
            }
        }
    }
    std::fill(output, output + 7 * n, 0);
    for (int k = 0; k < n; ++k) {
        const int j = static_cast<int>(candidates[k]);
        const auto actions = joint_actions(j);
        const Cell goal[slots] = {cell_at(targets, j * slots), cell_at(targets, j * slots + 1),
                                  cell_at(targets, j * slots + 2)};
        int32_t* count = output + 7 * k;
        for (int i = 0; i < slots; ++i) {
            int hits = 0;
            bool earlier = false;
            for (int s = 0; s < slots; ++s) {
                if (strike(actions[s]) && goal[s] == goal[i]) {
                    ++hits;
                    earlier |= s < i;
                }
            }
            const int target = clamp_index(goal[i], h, w);
            const int tile = board[target];
            const bool enemy = owner[target] != 0;
            const bool capture = enemy && hits > threats[target];
            const bool occupied = tile >= 2 && tile <= 4;
            const bool protect = occupied && threats[target] > 0 && hits >= threats[target];
            const bool first_attack = strike(actions[i]) && !earlier;
            count[0] += first_attack && capture;
            count[1] += first_attack && capture && tile >= 5;
            count[2] += first_attack && protect;
            if (move(actions[i])) {
                const Cell start = cell_at(positions, i);
                const bool vacant = !occupied || move(actions[tile - 2]);
                const bool closer = distance[target] < distance[clamp_index(start, h, w)];
                count[3] += vacant && ((closer && !enemy) || capture);
                count[4] += (enemy && !capture) || !vacant;
                ++count[6];
            }
            count[5] += strike(actions[i]) && enemy;
        }
    }
}

namespace {
constexpr int agents = 2 * slots;
constexpr int reflect[] = {0, 1, 2, 4, 3, 5, 6, 8, 7};

Cell destination(Cell start, int action) {
    int direction = (action - 1) % 4;
    return {start.row + dr[direction], start.col + dc[direction]};
}

double mean_distance(const int* positions, const int32_t* distance, int scale) {
    double total = 0;
    int live = 0;
    for (int i = 0; i < slots; ++i) {
        if (positions[i] >= 0) {
            auto d = distance[positions[i]];
            total += d < 0 ? 1.0 : std::min(1.0, static_cast<double>(d) / scale);
            ++live;
        }
    }
    return live ? total / live : 1.0;
}

bool move_succeeds(int i, const int* targets, const int* occupied, int* outcome,
                   int* visiting, int depth) {
    if (outcome[i] >= 0) {
        return outcome[i] != 0;
    }
    if (visiting[i] >= 0) {
        return depth - visiting[i] != 2;
    }
    visiting[i] = depth;
    int blocker = occupied[targets[i]];
    bool success = blocker < 0
        || (targets[blocker] >= 0
            && move_succeeds(blocker, targets, occupied, outcome, visiting, depth + 1));
    visiting[i] = -1;
    outcome[i] = success;
    return success;
}
}

extern "C" void tactical_values(const uint8_t* owner, int h, int w, const int64_t* coordinates,
                               int prior_area, const int64_t* mine, int nm,
                               const int64_t* replies, int nr, double* values) {
    const int size = h * w;
    const int scale = h + w;
    Cell start[agents];
    int position[agents];
    for (int i = 0; i < agents; ++i) {
        start[i] = cell_at(coordinates, i);
        position[i] = in_bounds(start[i], h, w) ? start[i].row * w + start[i].col : -1;
    }
    std::vector<int32_t> before_distance(size), after_distance(size);
    distances(owner, h, w, 0, before_distance.data());
    const double before = mean_distance(position, before_distance.data(), scale);
    std::vector<uint8_t> board(size);
    std::vector<int> occupied(size);
    for (int row = 0; row < nm; ++row) {
        const auto allies = joint_actions(static_cast<int>(mine[row]));
        for (int col = 0; col < nr; ++col) {
            const auto enemies = joint_actions(static_cast<int>(replies[col]));
            int action[agents] = {allies[0], allies[1], allies[2], reflect[enemies[0]],
                                  reflect[enemies[1]], reflect[enemies[2]]};
            int strike_at[agents];
            int move_to[agents];
            for (int i = 0; i < agents; ++i) {
                strike_at[i] = move_to[i] = -1;
                if (position[i] >= 0 && action[i] > 0) {
                    Cell goal = destination(start[i], action[i]);
                    if (in_bounds(goal, h, w)) {
                        (strike(action[i]) ? strike_at : move_to)[i] = goal.row * w + goal.col;
                    }
                }
            }

            std::copy(owner, owner + size, board.begin());
            int area = prior_area;
            bool changed = false;
            for (int i = 0; i < agents; ++i) {
                if (strike_at[i] < 0) {
                    continue;
                }
                int hits[2] = {};
                for (int k = 0; k < agents; ++k) {
                    hits[k / slots] += strike_at[k] == strike_at[i];
                }
                if (hits[0] != hits[1]) {
                    const int victor = hits[1] > hits[0];
                    const int previous = board[strike_at[i]];
                    if (victor != previous) {
                        board[strike_at[i]] = victor;
                        area += previous - victor;
                        changed = true;
                    }
                }
            }

            std::fill(occupied.begin(), occupied.end(), -1);
            int balance = 0;
            int final_pos[agents];
            for (int i = 0; i < agents; ++i) {
                final_pos[i] = position[i];
                if (position[i] >= 0 && board[position[i]] != i / slots) {
                    final_pos[i] = -1;
                    balance += i < slots ? -1 : 1;
                }
                if (final_pos[i] < 0) {
                    move_to[i] = -1;
                } else {
                    occupied[final_pos[i]] = i;
                }
            }
            int outcome[agents], visiting[agents];
            for (int i = 0; i < agents; ++i) {
                visiting[i] = -1;
                int contenders = 0;
                for (int k = 0; k < agents; ++k) {
                    contenders += move_to[k] == move_to[i];
                }
                outcome[i] = move_to[i] < 0 || contenders > 1 ? 0 : -1;
            }
            for (int i = 0; i < agents; ++i) {
                if (move_to[i] >= 0 && move_succeeds(i, move_to, occupied.data(), outcome, visiting, 0)) {
                    final_pos[i] = move_to[i];
                    if (board[final_pos[i]] != i / slots) {
                        final_pos[i] = -1;
                        balance += i < slots ? -1 : 1;
                    }
                }
            }

            if (changed) {
                distances(board.data(), h, w, 0, after_distance.data());
            }
            const double after = mean_distance(
                final_pos, changed ? after_distance.data() : before_distance.data(), scale
            );
            const double gap_change = static_cast<double>(2 * (area - prior_area)) / size;
            values[row * nr + col] = gap_change + 0.03 * balance + 0.01 * (before - after);
        }
    }
}
