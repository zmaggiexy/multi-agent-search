"""No A/B planner. Search every turn, including when both opponents are hidden."""
from collections import deque
from pacman.capture import CaptureAgent, Directions
INF = 10**9

def createTeam(firstIndex, secondIndex, isRed, first='OffensiveAgent', second='DefensiveAgent'):
    memory = dict(roles={})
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
        m, i = self.shared, self.index
        self.tactical_turn += 1
        if 'arena' not in m:
            m['arena'] = _Arena(self, obs)
        b = m['arena']
        state = obs.getAgentState
        cell = lambda k: b.ids.get(obs.getAgentPosition(k))
        team = self.getTeam(obs)
        enemies = [k for k in self.getOpponents(obs) if state(k).isPacman]
        visible = [k for k in enemies if cell(k) is not None]
        gates = b.exits[1-i%2]
        intruders = [cell(k) for k in visible]
        goals = intruders or gates
        roles = dict.fromkeys(team, 'attack')
        if enemies:
            def priority(k):
                return (state(k).isPacman, state(k).numCarrying > 0,
                        min((b.cost[cell(k)][x] for x in goals), default=INF),
                        m['roles'].get(k) != 'defend', k)
            roles[min(team, key=priority)] = 'defend'
        m['roles'] = roles
        # A responder prioritizes invaders (or the frontier) only for move ordering.
        reply_goals = goals if roles[i] == 'defend' else ()
        action = _tactical_action(self, obs, reply_goals)
        self.past_cells.append(cell(i))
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


def _tactical_action(agent, obs, reply_goals):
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

    # Predict one legal move given the teammate's role and simulated view.
    mate = me ^ 2
    defending = agent.shared['roles'].get(mate) == 'defend'
    coords = tuple(board.ids)  # ids were assigned in insertion order

    @lru_cache(None)
    def predict_mate(pieces, food, last_move=False):
        load, x = divmod(pieces[mate], n)
        cx, cy = coords[x]
        seen = []
        view = list(pieces)
        for j in rivals[mate]:
            p = pieces[j] % n
            px, py = coords[p]
            if abs(cx - px) + abs(cy - py) <= 5:
                seen.append(p)
            else:
                view[j] = -1
        visible = [j for j in active if view[j] >= 0]
        opponents = {i: [j for j in rivals[i] if view[j] >= 0] for i in visible}
        inside = [p for p in seen if owner[p] == who]
        outside = [p for p in seen if owner[p] != who]
        gates = dist_to_exit[1-who]  # protected side of each crossing
        mask = food & board.masks[who]
        if defending and inside and owner[x] == who:
            goals = inside
        elif defending or load or not mask:
            goals = gates
        else:
            goals = (food_choices(x, mask)[2],)

        def tie_break(move):
            _, y = move
            exposed = owner[y] != who
            danger = exposed and any(cost[y][p] <= 1 for p in outside)
            capture = not exposed and y in inside
            bank = load > 0 and not exposed
            distance = min((cost[y][g] for g in goals if g >= 0), default=0)
            return (not capture, not bank, danger, distance, y == x)

        # Select one branch by the same immediate rewards and position value
        # used by solve(). Keep the prior ordering only for exact ties.
        # The scores below are local to prediction, not added to the tree.
        best_score = -INF
        best_move = None
        for move in board.steps[x]:
            after, left, credit, catches = board.move(view, food, mate, move[1])
            score = 12 * credit
            if remaining > horizon:
                score += 3 * catches
            if left and not last_move:
                score += estimate(after, left, visible, opponents, (mate + 1) % 4)
            score *= 1 - 2 * who
            if (best_move is None or score > best_score or
                    (score == best_score and tie_break(move) < tie_break(best_move))):
                best_score, best_move = score, move
        return best_move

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
        if nodes > 5200 or (nodes % 48 == 0 and perf_counter() - start > .105):
            raise Limit
        if not food or ply == len(order):
            v = 0.0 if not food or remaining <= horizon else estimate(pieces, food)
            table[key] = v
            return v
        i = order[ply]
        red = i % 2 == 0
        # Weight opponent actions by their one-step Softmax policy.
        # Our value is red minus blue. Teammate prediction has one branch.
        chance = i % 2 != who
        best = 0.0 if chance else (-INF if red else INF)
        x = pieces[i] % n
        if i == mate:
            last_move = remaining <= horizon and ply == len(order) - 1
            branches = (predict_mate(pieces, food, last_move),)
        else:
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
    if reply_goals:
        actions = sorted(actions, key=lambda move: min(cost[move[1]][g] for g in reply_goals))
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
        predict_mate.cache_clear()
        food_choices.cache_clear()
        table.clear()
    return chosen
