"""Two agents using the same score-aware Softmax Expectimax search."""
from collections import deque
from pacman.capture import CaptureAgent, Directions
INF = 10**9

def createTeam(firstIndex, secondIndex, isRed, first=None, second=None):
    memory = {}
    return [Runner(k, memory) for k in (firstIndex, secondIndex)]

class Runner(CaptureAgent):
    def __init__(self, index, shared):
        super().__init__(index)
        self.shared = shared
        self.past_cells = deque(maxlen=8)
        self.tactical_turn = 0

    def _grid_data(self, gameState):
        walls = gameState.getWalls()
        return walls, walls.width, walls.height

    def _neighbors(self, position, walls, width, height):
        x, y = position
        for action, candidate in (
            (Directions.NORTH, (x, y + 1)),
            (Directions.SOUTH, (x, y - 1)),
            (Directions.EAST, (x + 1, y)),
            (Directions.WEST, (x - 1, y)),
        ):
            nx, ny = candidate
            if (0 <= nx < width and 0 <= ny < height
                    and candidate not in walls):
                yield action, candidate


    def chooseAction(self, obs):
        self.tactical_turn += 1
        if 'arena' not in self.shared:
            self.shared['arena'] = _Arena(self, obs)
        action = _tactical_action(self, obs)
        self.past_cells.append(self.shared['arena'].ids[obs.getAgentPosition(self.index)])
        return action


class _Arena:
    """Index walkable squares once per match and cache shortest path lengths."""
    def __init__(self, agent, obs):
        walls, w, h = agent._grid_data(obs)
        squares = [(x, y) for x in range(w) for y in range(h)
                   if (x, y) not in walls]
        self.ids = {p: k for k, p in enumerate(squares)}
        self.size = len(squares)
        self.owner = [int(x >= w // 2) for x, y in squares]
        self.born = tuple(self.ids[p] for p in obs.layout.positions)
        self.steps = []
        self.exits = [[], []]
        for k, p in enumerate(squares):
            moves = [(a, self.ids[q]) for a, q in agent._neighbors(p, walls, w, h)]
            moves.append((Directions.STOP, k))
            self.steps.append(moves)
            for _, q in moves:
                if self.owner[q] != self.owner[k]:
                    self.exits[self.owner[q]].append(k)  # final exposed square
        self.cost = []
        for k in range(self.size):
            dist = [999] * self.size
            dist[k] = 0
            todo = [k]
            for p in todo:
                for _, q in self.steps[p]:
                    if dist[q] == 999:
                        dist[q] = dist[p] + 1
                        todo.append(q)
            self.cost.append(dist)
        self.masks = [sum(1 << i for i in range(self.size) if self.owner[i] != c)
                      for c in (0, 1)]

    def move(self, pieces, dots, actor, dest):
        """One move. Each piece encodes its square + size * carried food.
        Return a new position, remaining food, signed deposit and signed captures.
        Positive is red, negative is blue. Hidden pieces always stay at -1.
        """
        team = actor & 1
        n = self.size
        load = pieces[actor] // n
        new = list(pieces)
        credit = catches = 0
        if self.owner[dest] == team:
            credit = load
            load = 0
        elif (dots >> dest) & 1:
            dots ^= 1 << dest
            load += 1
        new[actor] = dest + n * load
        for j in (1-team, 3-team):
            if new[j] < 0 or new[j] % n != dest:
                continue
            if self.owner[dest] == team:
                new[j] = self.born[j]
                catches += 1
            else:
                new[actor] = self.born[actor]
                catches = -1
                break
        return (tuple(new), dots, -credit if team else credit,
                -catches if team else catches)


def _tactical_action(agent, obs):
    """Search the visible local game. A subproblem's value excludes past rewards."""
    from time import perf_counter
    from functools import lru_cache
    start = perf_counter()
    me = agent.index
    who = me & 1
    initial = [obs.getAgentPosition(j) for j in range(4)]
    board = agent.shared['arena']
    cost, n, owner = board.cost, board.size, board.owner
    root = tuple(board.ids[p] + n * obs.getAgentState(j).numCarrying
                 if p is not None else -1 for j, p in enumerate(initial))
    dots = sum(1 << board.ids[p] for p in obs.getFood())
    # Each agent has a local turn count, independent of teammate call order.
    remaining = 300 - 4 * (agent.tactical_turn - 1) - me
    horizon = min(8, remaining)
    order = [((me + offset) % 4) for offset in range(horizon)
             if root[(me + offset) % 4] >= 0]
    active = [j for j, v in enumerate(root) if v >= 0]
    rivals = {j: [i for i in active if i % 2 != j % 2] for j in active}
    dist_to_exit = board.exits
    # Cache the distances to the two closest food squares.
    @lru_cache(None)
    def food_choices(square, mask):
        d = cost[square]
        first, second, target = 40, 40, -1
        while mask:
            bit = mask & -mask
            f = bit.bit_length() - 1
            mask ^= bit
            v = d[f]
            if v < first:
                second, first, target = first, v, f
            elif v < second:
                second = v
        return first, second, target

    # Position evaluation uses the real score from our side, held fixed for
    # this decision. Scale urgency over the last 150 global actions.
    margin = agent.getScore(obs)
    late = max(0.0, (150 - remaining) / 150.0)
    def risk_weights(margin):
        if margin > 0:
            return 0.10, 5.0
        elif margin == 0:
            return 0.20 + 0.35 * late, 4.0 - late
        else:
            return 0.55 + 0.25 * late, 3.0 - late

    attack_weight, exposure_cost = risk_weights(margin)
    opp_attack, opp_exposure = risk_weights(-margin)

    def estimate(pieces, food, active=active, rivals=rivals, me=me,
                 who=who, attack_weight=attack_weight, exposure_cost=exposure_cost):
        # Red-minus-blue position value. Discount cargo if an
        # opponent can close every route before the carrier crosses the border.
        pos = [v % n for v in pieces]
        total = 0
        prev = [None, None]
        for i in active:
            team = i & 1
            side = 1 - 2*team
            x, load = pos[i], pieces[i] // n
            d = cost[x]
            mask = food & board.masks[team]
            near, alt, goal = food_choices(x, mask)
            value = 0
            if mask:
                if prev[team] == goal:
                    near += min(3, alt - near)
                prev[team] = goal
                value -= (attack_weight if team == who and not load else 0.20) * near
            if load:
                # 'me' is the next actor at this evaluation point.
                best = -10
                for edge in dist_to_exit[team]:
                    steps = d[edge]
                    pressure = 10
                    for j in rivals[i]:
                        lead = cost[pos[j]][edge] - steps - int((j-me)%4 < (i-me)%4)
                        if lead < pressure:
                            pressure = lead
                    v = (8 if pressure > 0 else 1.2) - 0.55*steps
                    best = max(best, v)
                value += max(0.25, best) * load
            if owner[x] != team:
                nearest = min((d[pos[j]] for j in rivals[i] if owner[pos[j]] != team), default=99)
                if nearest <= 1:
                    value -= (exposure_cost if team == who else 4)
            total += side * value
        return total

    coords = tuple(board.ids)
    from math import exp
    temperature = 1.0

    def opponent_distribution(pieces, food, i, moves, last_move):
        # Only model information available from the acting opponent's square.
        # Unknown pieces stay hidden. Include Stop in the action distribution.
        cx, cy = coords[pieces[i] % n]
        view = list(pieces)
        for j in rivals[i]:
            px, py = coords[pieces[j] % n]
            if abs(cx - px) + abs(cy - py) > 5:
                view[j] = -1
        visible = [j for j in active if view[j] >= 0]
        opponents = {k: [j for j in rivals[k] if view[j] >= 0] for k in visible}
        logits = []
        for _, y in moves:
            after, left, bank, take = board.move(view, food, i, y)
            score = 12 * bank + (0 if remaining <= horizon else 3 * take)
            if left and not last_move:
                score += estimate(after, left, visible, opponents, (i + 1) % 4,
                                  i & 1, opp_attack, opp_exposure)
            logits.append(score * (1 - 2 * (i & 1)))
        peak = max(logits)
        weights = [exp((v - peak) / temperature) for v in logits]
        total = sum(weights)
        return [w / total for w in weights]

    nodes = 0
    table = {}
    class Limit(Exception):
        pass

    def solve(pieces, food, ply):
        nonlocal nodes
        key = (ply, pieces, food)
        if key in table:
            return table[key]
        nodes += 1
        if (nodes % 48 == 0 and perf_counter() - start > .300):
            raise Limit
        if not food or ply == len(order):
            v = 0.0 if not food or remaining <= horizon else estimate(pieces, food)
            table[key] = v
            return v
        i = order[ply]
        red = i % 2 == 0
        # Weight opponent actions by their one-step Softmax policy.
        # Our value is red minus blue. Both teammates optimize the same team value.
        chance = i % 2 != who
        best = 0.0 if chance else (-INF if red else INF)
        x = pieces[i] % n
        branches = ordered[i].get(x, board.steps[x])
        if chance:
            last_move = remaining <= horizon and ply == len(order) - 1
            probabilities = opponent_distribution(pieces, food, i, branches, last_move)
        for k, (_, y) in enumerate(branches):
            nxt, rem, bank, take = board.move(pieces, food, i, y)
            reward = 12*bank + (0 if remaining <= horizon else 3*take)
            val = reward + solve(nxt, rem, ply+1)
            if chance:
                best += probabilities[k] * val
            elif (val > best if red else val < best):
                best = val
        table[key] = best
        return best

    ordered = {}
    for i in active:
        square = root[i] % n
        if root[i] >= n:
            goals = dist_to_exit[i % 2]
        else:
            goals = [j for j in range(n) if (dots>>j)&1 and owner[j] != i%2]
        focus = min(goals, key=cost[square].__getitem__, default=square)
        ordered[i] = {}
        for x, dx in enumerate(cost[square]):
            if dx <= 1:
                ordered[i][x] = sorted(board.steps[x], key=lambda m:cost[focus][m[1]])
    actions = ordered[me][root[me] % n]
    chosen = actions[0][0]
    bound = -INF if who == 0 else INF
    try:
        for action, y in actions:
            nxt, rem, bank, take = board.move(root, dots, me, y)
            extra = 12*bank + (0 if remaining <= horizon else 3*take)
            if remaining > horizon:
                extra += (1 - 2*who) * (-0.14*agent.past_cells.count(y))
            result = extra + solve(nxt, rem, 1)
            if (result > bound if who == 0 else result < bound):
                bound, chosen = result, action
    except Limit:
        # Keep the best completed branch, or the first move if none finished.
        pass
    finally:
        food_choices.cache_clear()
        table.clear()
    return chosen
