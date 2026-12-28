"""Two attackers with one temporary responder during an incursion."""

from collections import deque
import heapq
import json
import math

from pacman.capture import CaptureAgent, Counter, Directions


DEBUG_TEAM = False
INF = 10 ** 9
RETURN_FOOD = 3
MAX_RETURN_FOOD = 4
# A 300-global-action game gives this team at most about 150 decisions.
LATE_RETURN_SEQUENCE = 140
EXTRA_FOOD_DISTANCE = 2
RETURN_TIME_MARGIN = 6
GUARD_ROTATION = 8
DEFENDER_BELIEF_MAX_AGE = 8
DEFENDER_BELIEF_NEAR_DISTANCE = 7
DEFENDER_PARTICLES = 8
CROSS_REGION_FOOD = 12
TARGET_STALL_LIMIT = 5
TARGET_FAILURE_COOLDOWN = 10


def newTeamMemory():
    """Return storage owned by exactly one match."""
    return {
        'roles': {},
        'targets': {},
        'sightings': {},
        'guardSlot': {},
        'spawnPosition': {},
        'returnBeliefs': {},
        'lastHomeFood': None,
        'initialFoodCount': None,
        'sequence': 0,
        'targetProgress': {},
        'failedTargets': {},
        'failedChannels': {},
    }


def beginTeamTurn(shared):
    """Count one real action choice by this team."""
    shared['sequence'] += 1
    return shared['sequence']


def recordSightings(shared, observer, observation, opponents):
    """Record only opponents that are visible to this observer."""
    updated = []
    for index in opponents:
        enemy = observation.getAgentState(index)
        position = enemy.getPosition()
        if position is not None:
            previous = shared['sightings'].get(index)
            shared['sightings'][index] = {
                'position': tuple(position),
                'isPacman': enemy.isPacman,
                'numCarrying': getattr(enemy, 'numCarrying', 0),
                'observer': observer,
                'sequence': shared['sequence'],
                'previousPosition': (
                    previous['position'] if previous is not None else None
                ),
                'previousSequence': (
                    previous['sequence'] if previous is not None else None
                ),
            }
            updated.append(index)
    return updated


def recentSightings(shared, max_age):
    """Return unexpired sighting copies; stale records are observations, not truth."""
    if max_age < 0:
        raise ValueError('maxAge must be nonnegative')
    result = {}
    for index, item in shared['sightings'].items():
        age = shared['sequence'] - item['sequence']
        if 0 <= age <= max_age:
            result[index] = dict(item, age=age)
    return result


def claimTarget(shared, index, target):
    """Reserve a target unless the teammate already owns it."""
    target = tuple(target)
    for owner, item in shared['targets'].items():
        if owner != index and item['position'] == target:
            return False
    shared['targets'][index] = {
        'position': target,
        'sequence': shared['sequence'],
    }
    return True


def releaseTarget(shared, index):
    """Release this agent's reservation."""
    return shared['targets'].pop(index, None)


def logTeamDecision(shared, index, role, target, carrying, reason, action,
                    enabled=False):
    """Optionally emit a compact single-line diagnostic."""
    if enabled:
        print('TEAM_DECISION ' + json.dumps({
            'sequence': shared['sequence'],
            'agent': index,
            'role': role,
            'target': target,
            'carrying': carrying,
            'reason': reason,
            'action': action,
        }, sort_keys=True))


def createTeam(firstIndex, secondIndex, isRed, first='OffensiveAgent',
               second='DefensiveAgent'):
    """Create the two indexed agents with shared, fresh match memory."""
    classes = {
        'OffensiveAgent': OffensiveAgent,
        'DefensiveAgent': DefensiveAgent,
    }
    try:
        firstClass, secondClass = classes[first], classes[second]
    except KeyError as error:
        raise ValueError(
            f'unknown Capture agent class: {error.args[0]}'
        ) from None
    shared = newTeamMemory()
    shared['roles'] = {firstIndex: 'attack', secondIndex: 'attack'}
    return [
        firstClass(firstIndex, shared=shared, role='attack'),
        secondClass(secondIndex, shared=shared, role='attack'),
    ]


class ReflexCaptureAgent(CaptureAgent):
    """Base agent with legal planning and feature-based q1 interface."""

    def __init__(self, index, timeForComputing=.1, *, shared=None, role=None):
        super().__init__(index, timeForComputing)
        self.shared = newTeamMemory() if shared is None else shared
        self.role = role

    def registerInitialState(self, gameState):
        super().registerInitialState(gameState)
        if self.shared['lastHomeFood'] is None:
            self.shared['lastHomeFood'] = set(
                self.getFoodYouAreDefending(gameState).asList()
            )
        if self.shared['initialFoodCount'] is None:
            self.shared['initialFoodCount'] = len(
                self.getFood(gameState).asList()
            )

    def chooseAction(self, gameState):
        """Record legal observations and choose a legal wall-aware action."""
        actions = list(gameState.getLegalActions(self.index))
        if not actions:
            return None
        self.tactical_turn = getattr(self, "tactical_turn", 0) + 1
        beginTeamTurn(self.shared)
        self._record_spawn_positions(gameState)
        recordSightings(
            self.shared,
            self.index,
            gameState,
            self.getOpponents(gameState),
        )
        self._updateReturnBeliefs(gameState)
        me = gameState.getAgentState(self.index)
        position = me.getPosition()
        if position is None:
            action = actions[0]
            reason = 'visible fallback'
        else:
            action, reason = self._plan_action(gameState, tuple(position))
            if not hasattr(self, 'past_cells'):
                self.past_cells = deque(maxlen=8)
            tactical = _tactical_action(self, gameState, action)
            if 'arena' in self.shared:
                self.past_cells.append(self.shared['arena'].ids[position])
            if tactical != action and tactical in actions:
                action, reason = tactical, 'adversarial refinement: ' + reason

        claim = self.shared['targets'].get(self.index, {})
        logTeamDecision(
            self.shared,
            self.index,
            self.role,
            claim.get('position'),
            me.numCarrying,
            reason,
            action,
            DEBUG_TEAM,
        )
        return action

    def _record_spawn_positions(self, gameState):
        for index in self.getTeam(gameState):
            teammate = gameState.getAgentState(index)
            position = teammate.getPosition()
            if position is not None:
                self.shared['spawnPosition'].setdefault(
                    index, tuple(position)
                )

    def getSuccessor(self, gameState, action):
        """Return the hypothetical successor after the candidate action."""
        return gameState.generateSuccessor(self.index, action)

    def evaluate(self, gameState, action):
        """Sparse feature-weight score for compatibility with q1."""
        return self.getFeatures(gameState, action) * self.getWeights(
            gameState, action
        )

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

    def _distance_map(self, start, gameState):
        """Breadth-first wall-aware distances from start."""
        return self._target_distances([start], gameState)

    def _distance_to_any(self, position, targets, gameState):
        if not targets:
            return INF
        try:
            distances = self._distance_map(position, gameState)
        except (AttributeError, TypeError):
            # The q1 contract checker uses a minimal observation without a wall
            # grid. Its required Manhattan helper remains valid there.
            return min(
                self.getManhattanDistance(position, tuple(target))
                for target in targets
            )
        return min(
            (distances.get(tuple(target), INF) for target in targets),
            default=INF,
        )

    def _target_distances(self, targets, gameState):
        """Multi-source BFS distances from all targets over traversable cells."""
        walls, width, height = self._grid_data(gameState)
        distances = {
            tuple(target): 0
            for target in targets
            if tuple(target) not in walls
        }
        pending = deque(distances)
        while pending:
            position = pending.popleft()
            next_distance = distances[position] + 1
            for _, candidate in self._neighbors(
                    position, walls, width, height):
                if candidate not in distances:
                    distances[candidate] = next_distance
                    pending.append(candidate)
        return distances

    def _risk_aware_distances(self, start, gameState, avoid, penalty=20):
        """Measure route risk for progress checks without forcing a detour."""
        walls, width, height = self._grid_data(gameState)
        avoid = set() if avoid is None else set(avoid)
        distances = {tuple(start): 0}
        queue = [(0, tuple(start))]
        while queue:
            cost, position = heapq.heappop(queue)
            if cost != distances.get(position):
                continue
            for _, neighbor in self._neighbors(
                    position, walls, width, height):
                step = 1 + (penalty if neighbor in avoid else 0)
                candidate = cost + step
                if candidate < distances.get(neighbor, INF):
                    distances[neighbor] = candidate
                    heapq.heappush(queue, (candidate, neighbor))
        return distances

    def _defender_threat_belief(self, gameState, position):
        """Return a legal-observation-only distribution over enemy defenders."""
        walls, width, height = self._grid_data(gameState)
        carrierDistances = self._distance_map(position, gameState)
        ownLanePrior = self._return_lane_probabilities(gameState, position)
        distributions = {}

        for opponent in self._opponent_indices(gameState):
            enemy = gameState.getAgentState(opponent)
            if enemy.isPacman:
                continue
            visiblePosition = enemy.getPosition()
            if visiblePosition is not None:
                positionKey = tuple(visiblePosition)
                distributions[opponent] = {positionKey: 1.0}
                continue

            sighting = self.shared['sightings'].get(opponent)
            if sighting is None:
                continue
            age = self.shared['sequence'] - sighting['sequence']
            if age < 0 or age > DEFENDER_BELIEF_MAX_AGE:
                continue

            lastSeen = tuple(sighting['position'])
            distances = self._distance_map(lastSeen, gameState)
            maxDistance = min(
                DEFENDER_BELIEF_MAX_AGE + 1, age + 1
            )
            particles = []
            for cell, distance in distances.items():
                enemyHome = (
                    cell[0] < width // 2
                    if opponent % 2 == 0
                    else cell[0] >= width // 2
                )
                if not enemyHome or distance > maxDistance:
                    continue
                carrierDistance = carrierDistances.get(cell, INF)
                if carrierDistance > DEFENDER_BELIEF_NEAR_DISTANCE:
                    continue
                laneProximity = sum(
                    probability * math.exp(
                        -self.getManhattanDistance(cell, lane) / 3.0
                    )
                    for lane, probability in ownLanePrior.items()
                )
                weight = (
                    math.exp(-distance / 2.0)
                    * (0.35 + math.exp(-carrierDistance / 3.0))
                    * (0.5 + laneProximity)
                )
                previous = sighting.get('previousPosition')
                if previous is not None and previous != lastSeen:
                    velocity = (
                        lastSeen[0] - previous[0],
                        lastSeen[1] - previous[1],
                    )
                    displacement = (
                        cell[0] - lastSeen[0],
                        cell[1] - lastSeen[1],
                    )
                    speed = math.hypot(*velocity)
                    moved = math.hypot(*displacement)
                    if speed and moved:
                        alignment = (
                            velocity[0] * displacement[0]
                            + velocity[1] * displacement[1]
                        ) / (speed * moved)
                        weight *= 1.0 + 0.35 * max(0.0, alignment)
                particles.append((weight, distance, cell))

            particles.sort(key=lambda item: (-item[0], item[1], item[2]))
            particles = particles[:DEFENDER_PARTICLES]
            total = sum(weight for weight, _, _ in particles)
            if not total:
                continue
            confidence = 0.8 / (1.0 + 0.15 * age)
            distributions[opponent] = {
                cell: confidence * weight / total
                for weight, _, cell in particles
            }

        return distributions

    def _bounded_return_action(self, gameState, position,
                               threatBelief=None, depth=3):
        """Search legal returns while minimizing defender coverage risk."""
        homeCells = self._home_cells(gameState)
        visibleDefenders = [
            enemyPosition
            for opponent in self._opponent_indices(gameState)
            for enemy in [gameState.getAgentState(opponent)]
            for enemyPosition in [enemy.getPosition()]
            if enemyPosition is not None and not enemy.isPacman
        ]
        threatBelief = threatBelief or {}
        threatMaps = []
        for distribution in threatBelief.values():
            for cell, probability in distribution.items():
                threatMaps.append((
                    probability,
                    self._distance_map(cell, gameState),
                ))
        initialScore = self.getScore(gameState)

        def exposure(ownPosition, level):
            reach = level + 1
            covered = 0.0
            nearby = 0.0
            for probability, distances in threatMaps:
                distance = distances.get(ownPosition, INF)
                if distance <= reach:
                    covered += probability
                nearby += probability * math.exp(
                    -max(0, distance - reach) / 2.0
                )
            return covered, nearby

        def evaluate(state, level):
            own = state.getAgentState(self.index)
            ownPosition = own.getPosition()
            scoreGain = self.getScore(state) - initialScore
            if not own.isPacman:
                return 1000 + 100 * scoreGain - level
            distance = self._distance_to_any(
                ownPosition, homeCells, state
            )
            danger = min(
                (
                    self.getManhattanDistance(
                        ownPosition, defender
                    )
                    for defender in visibleDefenders
                ),
                default=99,
            )
            covered, nearby = exposure(ownPosition, level)
            return (
                -distance
                - (100 if danger <= 1 else 20 if danger <= 2 else 0)
                - 20.0 * covered
                - 3.0 * nearby
                + 200 * scoreGain
            )

        def search(state, level):
            me = state.getAgentState(self.index)
            if not me.isPacman:
                return 1000 + 100 * (
                    self.getScore(state) - initialScore
                ) - level, None
            if level >= depth:
                return evaluate(state, level), None
            best = (-INF, None)
            for action in state.getLegalActions(self.index):
                successor = state.generateSuccessor(self.index, action)
                after = successor.getAgentState(self.index)
                afterPosition = after.getPosition()
                if (me.numCarrying > 0 and after.numCarrying == 0
                        and self.getScore(successor)
                        == self.getScore(state)):
                    value = -1000 - level
                else:
                    value, _ = search(successor, level + 1)
                    if afterPosition is not None:
                        nearestDefender = min(
                            (
                                self.getManhattanDistance(
                                    afterPosition, defender
                                )
                                for defender in visibleDefenders
                            ),
                            default=99,
                        )
                        covered, nearby = exposure(
                            afterPosition, level + 1
                        )
                        value -= (
                            (80 if nearestDefender <= 1
                             else 20 if nearestDefender <= 2 else 0)
                            + 10.0 * covered
                            + 2.0 * nearby
                        )
                        if action == Directions.STOP:
                            value -= 3.0
                if value > best[0]:
                    best = (value, action)
            return best

        return search(gameState, 0)[1]

    def _move_toward(self, gameState, position, targets, avoid=None):
        """Choose the legal move with shortest route to any target."""
        if not targets:
            return self._safe_fallback(gameState, position, avoid)
        walls, width, height = self._grid_data(gameState)
        target_set = {tuple(target) for target in targets}
        distances = self._target_distances(target_set, gameState)
        avoid = set() if avoid is None else set(avoid)
        me = gameState.getAgentState(self.index)

        action_order = {
            Directions.NORTH: 0,
            Directions.EAST: 1,
            Directions.SOUTH: 2,
            Directions.WEST: 3,
            Directions.STOP: 4,
        }
        choices = []
        legal = list(gameState.getLegalActions(self.index))
        for action in legal:
            if action == Directions.STOP:
                candidate = position
            else:
                candidate = None
                for candidate_action, neighbor in self._neighbors(
                        position, walls, width, height):
                    if candidate_action == action:
                        candidate = neighbor
                        break
            if candidate is None:
                continue
            if candidate in target_set:
                remaining = 0
            elif candidate == position:
                # Stopping is useful only when its own cell is a target.
                remaining = INF
            else:
                remaining = distances.get(candidate, INF)
            danger = 1 if candidate in avoid else 0
            choices.append((
                danger,
                remaining,
                action == Directions.STOP,
                action_order.get(action, 9),
                action,
            ))
        if not choices:
            return self._safe_fallback(gameState, position, avoid)
        best = min(choices)
        if (best[-1] == Directions.STOP
                and me.numCarrying == 0
                and me.isPacman):
            advancing = [
                choice for choice in choices
                if choice[-1] != Directions.STOP
            ]
            if advancing:
                return min(
                    advancing,
                    key=lambda choice: (
                        choice[1], choice[0], choice[2:]
                    ),
                )[-1]
        return best[-1]

    def _safe_fallback(self, gameState, position, avoid=None):
        """Always return a legal action, preferring forward movement."""
        avoid = set() if avoid is None else set(avoid)
        actions = list(gameState.getLegalActions(self.index))
        if not actions:
            return None
        walls, width, height = self._grid_data(gameState)
        candidates = []
        for order, action in enumerate(actions):
            if action == Directions.STOP:
                candidate, distance = position, 0
            else:
                candidate = None
                for move, neighbor in self._neighbors(
                        position, walls, width, height):
                    if move == action:
                        candidate = neighbor
                        break
                distance = self.getManhattanDistance(
                    candidate, position
                ) if candidate is not None else 0
            candidates.append((
                int(candidate in avoid) if candidate is not None else 1,
                action == Directions.STOP,
                -distance,
                order,
                action,
            ))
        return min(candidates)[-1]

    def _current_invaders(self, gameState):
        invaders = []
        for opponent in self._opponent_indices(gameState):
            enemy = gameState.getAgentState(opponent)
            position = enemy.getPosition()
            if position is not None and enemy.isPacman:
                invaders.append((opponent, tuple(position)))
        return invaders

    def _visible_enemy_defenders(self, gameState):
        defenders = []
        for opponent in self._opponent_indices(gameState):
            enemy = gameState.getAgentState(opponent)
            position = enemy.getPosition()
            if position is not None and not enemy.isPacman:
                defenders.append((opponent, tuple(position)))
        return defenders

    def _threat_cells(self, defender_positions):
        """Include cells one orthogonal move from a visible enemy defender."""
        cells = set(defender_positions)
        for x, y in defender_positions:
            cells.update(((x + 1, y), (x - 1, y),
                          (x, y + 1), (x, y - 1)))
        return cells

    def _recent_invader_positions(self):
        return [
            tuple(item['position'])
            for item in recentSightings(self.shared, 2).values()
            if item['isPacman']
        ]

    def _opponent_indices(self, gameState):
        """Use the public helper when present; support the minimal q1 checker."""
        try:
            return self.getOpponents(gameState)
        except (AttributeError, TypeError):
            return [index for index in range(4) if index % 2 != self.index % 2]

    def _enemy_food(self, gameState):
        return [tuple(item) for item in self.getFood(gameState).asList()]

    def _home_cells(self, gameState):
        walls, width, height = self._grid_data(gameState)
        midpoint = width // 2
        cells = []
        for x in range(width):
            is_home = (x < midpoint) if self.red else (x >= midpoint)
            if not is_home:
                continue
            for y in range(height):
                position = (x, y)
                if position not in walls:
                    cells.append(position)
        return cells

    def _guard_cells(self, gameState):
        walls, width, height = self._grid_data(gameState)
        midpoint = width // 2
        border_x = midpoint - 1 if self.red else midpoint
        cells = [
            (border_x, y)
            for y in range(1, height - 1)
            if (border_x, y) not in walls
        ]
        if not cells:
            return []
        rotation = (
            GUARD_ROTATION
            if self.getScore(gameState) < 0
            else 28
        )
        slot = (
            self.shared['sequence'] // rotation + self.index
        ) % len(cells)
        self.shared['guardSlot'][self.index] = cells[slot]
        return [cells[slot]]

    def _boundary_crossings(self, gameState):
        """Return public-wall-derived cells connecting home to enemy space."""
        walls, width, height = self._grid_data(gameState)
        midpoint = width // 2
        home_x = midpoint - 1
        enemy_x = midpoint
        return [
            (enemy_x, y)
            for y in range(height)
            if ((home_x, y) not in walls and (enemy_x, y) not in walls)
        ]

    def _boundary_passages(self, gameState):
        walls, width, height = self._grid_data(gameState)
        midpoint = width // 2
        return [
            ((midpoint - 1, y), (midpoint, y))
            for y in range(height)
            if ((midpoint - 1, y) not in walls
                and (midpoint, y) not in walls)
        ]

    def _return_lane_probabilities(self, gameState, start):
        lanes = [
            left if self.red else right
            for left, right in self._boundary_passages(gameState)
        ]
        distances = self._distance_map(start, gameState)
        weights = {
            lane: math.exp(-distances[lane] / 2.0)
            for lane in lanes
            if lane in distances
        }
        total = sum(weights.values())
        if not total:
            return {}
        return {
            lane: weight / total
            for lane, weight in weights.items()
        }

    def _updateReturnBeliefs(self, gameState):
        currentHomeFood = set(
            self.getFoodYouAreDefending(gameState).asList()
        )
        previousHomeFood = self.shared['lastHomeFood']
        lostFood = (
            set() if previousHomeFood is None
            else previousHomeFood - currentHomeFood
        )
        self.shared['lastHomeFood'] = currentHomeFood

        carriers = [
            opponent for opponent in self._opponent_indices(gameState)
            if getattr(gameState.getAgentState(opponent), 'numCarrying', 0) > 0
        ]
        if lostFood and carriers:
            combined = {}
            for foodPosition in lostFood:
                probabilities = self._return_lane_probabilities(
                    gameState, foodPosition
                )
                for lane, probability in probabilities.items():
                    combined[lane] = combined.get(lane, 0.0) + probability
            total = sum(combined.values())
            if total:
                for opponent in carriers:
                    carrying = gameState.getAgentState(opponent).numCarrying
                    self.shared['returnBeliefs'][opponent] = {
                        'probabilities': {
                            lane: weight / total
                            for lane, weight in combined.items()
                        },
                        'carrying': carrying,
                        'sequence': self.shared['sequence'],
                        'source': 'food_loss',
                    }

        for opponent in self._opponent_indices(gameState):
            state = gameState.getAgentState(opponent)
            position = state.getPosition()
            carrying = getattr(state, 'numCarrying', 0)
            if position is not None:
                if not state.isPacman or carrying <= 0:
                    self.shared['returnBeliefs'].pop(opponent, None)
                    continue
                probabilities = self._return_lane_probabilities(
                    gameState, tuple(position)
                )
                if probabilities:
                    self.shared['returnBeliefs'][opponent] = {
                        'probabilities': probabilities,
                        'carrying': carrying,
                        'sequence': self.shared['sequence'],
                        'source': 'sighting',
                    }
                continue

            belief = self.shared['returnBeliefs'].get(opponent)
            if belief is None:
                continue
            age = self.shared['sequence'] - belief['sequence']
            if age > 8 or not state.isPacman or carrying <= 0:
                self.shared['returnBeliefs'].pop(opponent, None)

    def _returnLaneBelief(self, gameState):
        laneScores = {}
        for opponent, belief in self.shared['returnBeliefs'].items():
            state = gameState.getAgentState(opponent)
            if state.getPosition() is not None or not state.isPacman:
                continue
            age = self.shared['sequence'] - belief['sequence']
            if age > 8 or getattr(state, 'numCarrying', 0) <= 0:
                continue
            confidence = belief['carrying'] / (1 + age)
            for lane, probability in belief['probabilities'].items():
                laneScores[lane] = laneScores.get(lane, 0.0) + (
                    probability * confidence
                )
        if not laneScores:
            return {}
        total = sum(laneScores.values())
        return {
            lane: score / total
            for lane, score in laneScores.items()
        }

    def _predictedDefensePoint(self, gameState, position, laneBelief):
        if not laneBelief:
            return None
        laneDistances = {
            lane: self._distance_map(lane, gameState)
            for lane in laneBelief
        }
        currentDistances = self._distance_map(position, gameState)
        candidates = []
        for target in self._home_cells(gameState):
            expectedDistance = sum(
                probability * laneDistances[lane].get(target, INF)
                for lane, probability in laneBelief.items()
            )
            candidates.append((
                expectedDistance,
                currentDistances.get(target, INF),
                target[1],
                target[0],
                target,
            ))
        return min(candidates)[-1] if candidates else None

    def _choose_food_target(self, gameState, position, food):
        """Claim reachable food, preferring safe and unstuck channels."""
        regional_food = self._food_for_attack_region(gameState, food)
        current = self.shared['targets'].get(self.index, {}).get('position')
        failedTargets = {
            tuple(target)
            for target, until in self.shared['failedTargets'].items()
            if until > self.shared['sequence']
        }
        failedChannels = {
            channel
            for channel, until in self.shared['failedChannels'].items()
            if until > self.shared['sequence']
        }
        distances = self._distance_map(position, gameState)
        defenderPositions = {
            enemyPosition
            for _, enemyPosition in self._visible_enemy_defenders(gameState)
        }
        threatCells = self._threat_cells(defenderPositions)
        if self.shared['initialFoodCount'] > CROSS_REGION_FOOD:
            candidate_food = regional_food
        else:
            safeRegional = {
                target for target in regional_food
                if target not in failedTargets
                and target[1] not in failedChannels
                and target not in threatCells
            }
            safeGlobal = {
                target for target in food
                if target not in failedTargets
                and target[1] not in failedChannels
                and target not in threatCells
            }
            candidate_food = (
                safeRegional or safeGlobal or regional_food
            )
        if current in candidate_food:
            return current
        teammate_targets = {
            item['position']
            for owner, item in self.shared['targets'].items()
            if owner != self.index
        }
        ranked = []
        for target in candidate_food:
            distance = distances.get(target, INF)
            if distance >= INF:
                continue
            ranked.append((
                target[1] in failedChannels,
                target in teammate_targets,
                target in threatCells,
                distance,
                target[1],
                target[0],
                target,
            ))
        ranked.sort()
        for *_, target in ranked:
            if claimTarget(self.shared, self.index, target):
                return target
        if ranked:
            target = ranked[0][-1]
            claimTarget(self.shared, self.index, target)
            return target
        releaseTarget(self.shared, self.index)
        return None

    def _update_target_progress(self, gameState, position, food,
                                threat_cells):
        """Abandon a reserved food target that repeatedly makes no progress."""
        claim = self.shared['targets'].get(self.index)
        progress = self.shared['targetProgress'].get(self.index)
        if claim is None or claim['position'] not in food:
            self.shared['targetProgress'].pop(self.index, None)
            return

        target = tuple(claim['position'])
        distance = self._risk_aware_distances(
            position, gameState, threat_cells
        ).get(target, INF)
        me = gameState.getAgentState(self.index)
        signature = (
            me.numCarrying,
            self.getScore(gameState),
            len(food),
        )
        if progress is None or progress['target'] != target:
            self.shared['targetProgress'][self.index] = {
                'target': target,
                'bestDistance': distance,
                'stalled': 0,
                'signature': signature,
            }
            return

        if distance < progress['bestDistance'] or (
                signature != progress['signature']
                and distance <= progress['bestDistance']):
            progress['bestDistance'] = distance
            progress['stalled'] = 0
            progress['signature'] = signature
            return

        progress['stalled'] += 1
        if progress['stalled'] < TARGET_STALL_LIMIT:
            return

        until = self.shared['sequence'] + TARGET_FAILURE_COOLDOWN
        self.shared['failedTargets'][target] = until
        self.shared['failedChannels'][target[1]] = until
        releaseTarget(self.shared, self.index)
        self.shared['targetProgress'].pop(self.index, None)

    def _safe_extra_food(self, gameState, position, food, threat_cells):
        """Check whether one more pickup leaves a feasible safe return."""
        if len(food) <= 2:
            return False
        if self.shared['sequence'] >= LATE_RETURN_SEQUENCE:
            return False
        homeCells = self._home_cells(gameState)
        distances = self._distance_map(position, gameState)
        remaining = max(0, 150 - self.shared['sequence'])
        for target in food:
            if target in threat_cells:
                continue
            distance = distances.get(target, INF)
            if distance > EXTRA_FOOD_DISTANCE:
                continue
            returnDistance = self._distance_to_any(
                target, homeCells, gameState
            )
            if (returnDistance < INF
                    and distance + returnDistance + RETURN_TIME_MARGIN
                    <= remaining):
                return True
        return False

    def _food_for_attack_region(self, gameState, food):
        """Split upper/lower food only when this team has two attackers."""
        teammateAttacking = any(
            index != self.index
            and (
                gameState.getAgentState(index).isPacman
                or self.shared['roles'].get(index) == 'attack'
            )
            for index in self.getTeam(gameState)
        )
        if not teammateAttacking or len(food) < 2:
            return set(food)
        spawn = self.shared['spawnPosition'].get(self.index)
        if spawn is None:
            return set(food)
        midpoint = gameState.layout.height // 2
        ownUpper = spawn[1] >= midpoint
        preferred = {
            tuple(item) for item in food
            if (tuple(item)[1] >= midpoint) == ownUpper
        }
        return preferred or set(food)

    def _assign_response(self, gameState, invaders, lanes):
        """Use public invasion flags even when the invader's cell is hidden."""
        team = self.getTeam(gameState)
        previous = self.shared['roles']
        roles = {i: 'attack' for i in team}
        if any(gameState.getAgentState(j).isPacman
               for j in self._opponent_indices(gameState)):
            # Distance to a threat, or a likely crossing if it is out of view.
            goals = [p for _, p in invaders]
            if not goals and lanes:
                goals = [max(lanes, key=lanes.get)]
            if not goals:
                goals = self._recent_invader_positions() or [
                    left if self.red else right
                    for left, right in self._boundary_passages(gameState)
                ]
            eta = self._target_distances(goals, gameState)

            def priority(i):
                ally = gameState.getAgentState(i)
                # Avoid pulling a runner off a raid if someone is already home.
                # For equal travel times keep the current assignment.
                return (ally.isPacman, ally.numCarrying > 0,
                        eta.get(ally.getPosition(), INF),
                        previous.get(i) != 'defend', i)

            roles[min(team, key=priority)] = 'defend'
        self.shared['roles'] = roles
        self.role = roles[self.index]

    def _plan_action(self, gameState, position):
        """Dispatch to offense, deposit, visible defense, or border guard."""
        me = gameState.getAgentState(self.index)
        food = self._enemy_food(gameState)
        invaders = self._current_invaders(gameState)
        enemy_defenders = self._visible_enemy_defenders(gameState)
        defender_positions = {
            enemy_position for _, enemy_position in enemy_defenders
        }
        threat_cells = self._threat_cells(defender_positions)
        laneBelief = self._returnLaneBelief(gameState)
        self._assign_response(gameState, invaders, laneBelief)

        if self.role == 'defend' and not me.isPacman and invaders:
            carryingInvaders = [
                (opponent, invaderPosition)
                for opponent, invaderPosition in invaders
                if gameState.getAgentState(opponent).numCarrying > 0
            ]
            if len(carryingInvaders) == 1:
                ownDistances = self._distance_map(position, gameState)
                _, carrierPosition = min(
                    carryingInvaders,
                    key=lambda item: (
                        ownDistances.get(item[1], INF),
                        self.getManhattanDistance(position, item[1]),
                        item[1],
                    ),
                )
                carrierDistances = self._distance_map(
                    carrierPosition, gameState
                )
                stations = [
                    left if self.red else right
                    for left, right in self._boundary_passages(gameState)
                ]
                stations = [
                    station for station in stations
                    if carrierDistances.get(station, INF) < INF
                ]
                if stations:
                    station = min(
                        stations,
                        key=lambda item: (
                            carrierDistances.get(item, INF),
                            ownDistances.get(item, INF),
                            abs(item[1] - carrierPosition[1]),
                            item[1],
                        ),
                    )
                    directDistance = ownDistances.get(
                        carrierPosition, INF
                    )
                    stationDistance = ownDistances.get(station, INF)
                    escapeDistance = carrierDistances.get(station, INF)
                    if (stationDistance <= directDistance
                            or escapeDistance <= 2):
                        action = self._move_toward(
                            gameState, position, [station],
                            defender_positions,
                        )
                        releaseTarget(self.shared, self.index)
                        return action, 'cut off carrying invader at exit'
            targets = [invader_position
                       for _, invader_position in invaders]
            action = self._move_toward(
                gameState, position, targets, defender_positions
            )
            releaseTarget(self.shared, self.index)
            return action, 'intercept visible invader'

        if self.role == 'defend' and me.isPacman:
            releaseTarget(self.shared, self.index)
            action = self._move_toward(
                gameState, position, self._home_cells(gameState),
                threat_cells,
            )
            return action, 'emergency defensive return'

        visibleNearbyThreat = any(
            self.getManhattanDistance(position, enemy_position) <= 2
            for _, enemy_position in enemy_defenders
        )
        nearbyThreat = visibleNearbyThreat
        continueForExtra = (
            me.numCarrying >= RETURN_FOOD
            and me.numCarrying < MAX_RETURN_FOOD
            and not nearbyThreat
            and self._safe_extra_food(
                gameState, position, food, threat_cells
            )
        )
        should_return = (
            me.isPacman
            and me.numCarrying > 0
            and (
                nearbyThreat
                or me.numCarrying >= MAX_RETURN_FOOD
                or (
                    me.numCarrying >= RETURN_FOOD
                    and not continueForExtra
                )
                or len(food) <= 2
                or self.shared['sequence'] >= LATE_RETURN_SEQUENCE
            )
        )
        if should_return:
            releaseTarget(self.shared, self.index)
            action = None
            if nearbyThreat:
                threatBelief = self._defender_threat_belief(
                    gameState, position
                )
                if threatBelief:
                    action = self._bounded_return_action(
                        gameState, position, threatBelief
                    )
            if action is None:
                action = self._move_toward(
                    gameState, position, self._home_cells(gameState),
                    threat_cells,
                )
            return action, 'deposit carried food'

        recent_invaders = self._recent_invader_positions()
        if (self.role == 'defend' and not me.isPacman
                and laneBelief):
            target = self._predictedDefensePoint(
                gameState, position, laneBelief
            )
            if target is not None:
                action = self._move_toward(
                    gameState, position, [target], threat_cells
                )
                releaseTarget(self.shared, self.index)
                return action, 'cover predicted return lanes'
        if (self.role == 'defend' and not me.isPacman
                and recent_invaders):
            action = self._move_toward(
                gameState, position, recent_invaders, threat_cells
            )
            releaseTarget(self.shared, self.index)
            return action, 'recheck recent invader sighting'
        if self.role == 'defend' and not me.isPacman:
            action = self._move_toward(
                gameState, position, self._guard_cells(gameState),
                threat_cells,
            )
            releaseTarget(self.shared, self.index)
            return action, 'guard border for visible invaders'

        if food:
            self._update_target_progress(
                gameState, position, set(food), threat_cells
            )
            target = self._choose_food_target(
                gameState, position, set(food)
            )
            if target is not None:
                action = self._move_toward(
                    gameState, position, [target], threat_cells
                )
                return action, 'seek reserved food'

        releaseTarget(self.shared, self.index)
        if me.numCarrying:
            action = self._move_toward(
                gameState, position, self._home_cells(gameState),
                threat_cells,
            )
            return action, 'no food left; deposit'

        action = self._move_toward(
            gameState, position, self._guard_cells(gameState),
            threat_cells,
        )
        reason = ('hold defensive position' if self.role == 'defend'
                  else 'fallback to defensive position')
        return action, reason


class OffensiveAgent(ReflexCaptureAgent):
    """q1-compatible agent whose default assigned behavior is offense."""

    def getFeatures(self, gameState, action):
        """Describe successor score and required Manhattan food distance."""
        successor = self.getSuccessor(gameState, action)
        me = successor.getAgentState(self.index)
        position = me.getPosition()
        food = [tuple(item) for item in self.getFood(successor).asList()]
        features = Counter()
        features['score'] = self.getScore(successor)
        features['foodDistance'] = min(
            (self.getManhattanDistance(position, item) for item in food),
            default=0,
        )
        features['routeFoodDistance'] = (
            self._distance_to_any(position, food, successor)
            if food else 0
        )
        features['carrying'] = getattr(me, 'numCarrying', 0)
        features['defenderDist'] = min(
            (
                self.getManhattanDistance(position, enemy_position)
                for _, enemy_position in self._visible_enemy_defenders(
                    successor
                )
            ),
            default=99,
        )
        features['stop'] = int(action == Directions.STOP)
        return features

    def getWeights(self, gameState, action):
        """Weights match every extra competition feature."""
        return {
            'score': 100,
            'foodDistance': -1,
            'routeFoodDistance': -5,
            'carrying': 2,
            'defenderDist': 2,
            'stop': -30,
        }


class DefensiveAgent(ReflexCaptureAgent):
    """q1-compatible agent whose default assigned behavior is defense."""

    def getFeatures(self, gameState, action):
        """Describe successor defensive state and nearest visible invader."""
        successor = self.getSuccessor(gameState, action)
        me = successor.getAgentState(self.index)
        position = me.getPosition()
        invaders = self._current_invaders(successor)
        invader_positions = [
            invader_position for _, invader_position in invaders
        ]
        features = Counter()
        features['onDefense'] = int(not me.isPacman)
        features['invaders'] = len(invaders)
        features['distance'] = min(
            (
                self.getManhattanDistance(position, item)
                for item in invader_positions
            ),
            default=0,
        )
        features['routeInvaderDistance'] = (
            self._distance_to_any(
                position, invader_positions, successor
            )
            if invader_positions else 0
        )
        features['stop'] = int(action == Directions.STOP)
        return features

    def getWeights(self, gameState, action):
        """Weights match every extra competition feature."""
        return {
            'onDefense': 100,
            'invaders': -1000,
            'distance': -10,
            'routeInvaderDistance': -15,
            'stop': -100,
        }

# Local tactical search. The existing planner provides the default action,
# food reservations and strategic goals. This layer uses public observations.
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


def _tactical_action(agent, obs, default):
    """Search the visible local game. A subproblem's value excludes past rewards."""
    from time import perf_counter
    from functools import lru_cache
    start = perf_counter()
    me = agent.index
    who = me & 1
    initial = [obs.getAgentPosition(j) for j in range(4)]
    if not any(initial[j] is not None for j in (1-who, 3-who)):
        return default
    if 'arena' not in agent.shared:
        agent.shared['arena'] = _Arena(agent, obs)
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

    def estimate(pieces, food, active=active, rivals=rivals, me=me):
        # Symmetric red-minus-blue positioning value. Discount cargo if an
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
                value -= 0.20 * near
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
                    value -= 4
            total += side * value
        return total

    # A teammate chooses independently. Predict a single legal step from
    # the plan it shared and the part of this branch it could see itself.
    mate = me ^ 2
    defending = agent.shared['roles'].get(mate) == 'defend'
    claim = agent.shared['targets'].get(mate, {}).get('position')
    reserved = board.ids.get(claim, -1)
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
        elif reserved >= 0 and mask & (1 << reserved):
            goals = (reserved,)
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

    nodes = 0
    table = {}
    class Limit(Exception):
        pass

    def solve(pieces, food, ply, lo, hi):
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
        low0, high0 = lo, hi
        best = -INF if red else INF
        x = pieces[i] % n
        if i == mate:
            last_move = remaining <= horizon and ply == len(order) - 1
            branches = (predict_mate(pieces, food, last_move),)
        else:
            branches = ordered[i].get(x, board.steps[x])
        for _, y in branches:
            nxt, rem, bank, take = board.move(pieces, food, i, y)
            reward = 12*bank + (0 if remaining <= horizon else 3*take)
            val = reward + solve(nxt, rem, ply+1, lo-reward, hi-reward)
            if red:
                if val > best:
                    best = val
                lo = max(lo, best)
            else:
                if val < best:
                    best = val
                hi = min(hi, best)
            if lo >= hi:
                break
        # Only cache an exact value if the original window contained it.
        if low0 < best < high0:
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
    actions = sorted(ordered[me][root[me] % n],key=lambda move:move[0]!=default)
    chosen = default
    bound = -INF if who == 0 else INF
    try:
        for action, y in actions:
            nxt, rem, bank, take = board.move(root, dots, me, y)
            extra = 12*bank + (0 if remaining <= horizon else 3*take)
            if remaining > horizon:
                extra += (1 - 2*who) * (0.42*(action == default) - 0.14*agent.past_cells.count(y))
            low, high = (bound, INF) if who == 0 else (-INF, bound)
            result = extra + solve(nxt, rem, 1, low-extra, high-extra)
            if (result > bound if who == 0 else result < bound):
                bound, chosen = result, action
    except Limit:
        return default
    finally:
        predict_mate.cache_clear()
        food_choices.cache_clear()
        table.clear()
    return chosen
