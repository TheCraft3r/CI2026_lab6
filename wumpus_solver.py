from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import z3

from wumpus_world import Action, Direction, Percept, Position


class Z3WumpusAgent:
    _DIRECTION_DELTAS: Dict[Direction, Position] = {
        Direction.NORTH: (0, 1),
        Direction.EAST: (1, 0),
        Direction.SOUTH: (0, -1),
        Direction.WEST: (-1, 0),
    }

    def __init__(
        self,
        width: int = 4,
        height: int = 4,
        start: Position = (1, 1),
        pit_count: int = 3,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Map dimensions must be positive.")
        if not (1 <= start[0] <= width and 1 <= start[1] <= height):
            raise ValueError("The start position must be within the map boundaries.")
        if pit_count < 0 or pit_count + 1 > width * height - 1:
            raise ValueError("The map does not have enough cells for the requested hazards.")

        self.width = width
        self.height = height
        self.start = start
        self.pit_count = pit_count
        self.reset()

    def reset(self) -> None:
        # Reset agent
        self.position = self.start
        self.direction = Direction.EAST
        self.visited: Set[Position] = set()
        self._observations: List[Tuple[Position, bool, bool, bool]] = []
        self._wumpus_alive = True
        self._has_gold = False
        self._target: Optional[Position] = None

    def next_action(self, percept: Percept) -> Action:
        # Update agent state based on percept
        # As agent never shoots, this should never happen
        if percept.scream:
            self._wumpus_alive = False

        self.visited.add(self.position)
        self._observations.append(
            (self.position, percept.breeze, percept.stench, self._wumpus_alive)
        )

        if percept.glitter and not self._has_gold:
            self._has_gold = True
            return Action.GRAB

        # Builds solver
        solver, pits, wumpus = self._build_solver()
        if solver.check() != z3.sat:
            raise RuntimeError("Observed percepts conflict with the Wumpus World constraints.")

        # Determine safe cells
        safe = self._proven_safe_cells(solver, pits, wumpus)
        safe.update(self.visited)
        safe.add(self.position)
        paths = self._safe_paths(safe)

        # If the agent has the gold, prioritize return
        if self._has_gold:
            if self.position == self.start:
                return Action.CLIMB
            path = paths.get(self.start)
            if path is None:
                raise RuntimeError("The agent cannot find a known-safe route back to the start.")
            # If there is no path, then it's at the start, this is a failsafe
            if not path:
                return Action.CLIMB
            return self._action_toward(path[0])

        # If it already has a target, check if it hasn't been visited yet
        if self._target in self.visited:
            self._target = None

        # If no target, select one
        if self._target is None:
            # List of safest safe unexplored cells
            safe_frontier = [
                position
                for position in paths
                if position not in self.visited and position != self.position
            ]
            if safe_frontier:
                # Select closest safe unexplored cell
                self._target = min(
                    safe_frontier,
                    key=lambda position: len(paths[position]),
                )
            else:
                # If no safe unexplored cells, select the least risky
                self._target = self._least_risky_frontier(
                    solver, pits, wumpus, paths, safe
                )

        # Shouldn't happen, unless the gold doesn't exist and the agent has explored all reachable cells
        if self._target is None:
            raise RuntimeError("No unexplored reachable cell remains.")

        # Selects path to the target, and then the first action needed to reach it
        path = paths.get(self._target)
        if path is not None:
            if not path:
                raise RuntimeError("The selected exploration target is the current cell.")
            return self._action_toward(path[0])

        # If the target cannot be reached, move towards the closest neighbor of the target
        safe_neighbors = [
            neighbor
            for neighbor in self._adjacent(self._target)
            if neighbor in paths
        ]
        if not safe_neighbors:
            raise RuntimeError("The selected frontier is no longer reachable.")
        neighbor = min(
            safe_neighbors,
            key=lambda position: (len(paths[position]), position),
        )
        if neighbor != self.position:
            return self._action_toward(paths[neighbor][0])
        return self._action_toward(self._target)

    def _build_solver(
        self,
    ) -> Tuple[z3.Solver, Dict[Position, z3.BoolRef], Dict[Position, z3.BoolRef]]:
        positions = [
            (x, y)
            for x in range(1, self.width + 1)
            for y in range(1, self.height + 1)
        ]
        # Z3 bools for wumpus and pits in each position
        pits = {
            position: z3.Bool("pit_%d_%d" % position)
            for position in positions
        }
        wumpus = {
            position: z3.Bool("wumpus_%d_%d" % position)
            for position in positions
        }
        solver = z3.Solver()
        # Basic constraints (limited number of pits and 1 wumpus, not on same tile and not on start)
        solver.add(
            sum(
                [
                    z3.If(pits[position], 1, 0)
                    for position in positions
                ]
            )
            == self.pit_count
        )
        solver.add(
            sum([z3.If(wumpus[position], 1, 0) for position in positions]) == 1
        )
        for position in positions:
            solver.add(z3.Not(z3.And(pits[position], wumpus[position])))
        solver.add(z3.Not(pits[self.start]), z3.Not(wumpus[self.start]))

        # Check observations and add constraints
        for position, breeze, stench, wumpus_alive in self._observations:
            adjacent = self._adjacent(position)
            nearby_pits = (
                z3.Or([pits[neighbor] for neighbor in adjacent])
                if adjacent
                else z3.BoolVal(False)
            )
            solver.add(nearby_pits == z3.BoolVal(breeze))
            if wumpus_alive:
                nearby_wumpus = (
                    z3.Or([wumpus[neighbor] for neighbor in adjacent])
                    if adjacent
                    else z3.BoolVal(False)
                )
                solver.add(nearby_wumpus == z3.BoolVal(stench))
        return solver, pits, wumpus

    def _proven_safe_cells(
        self,
        solver: z3.Solver,
        pits: Dict[Position, z3.BoolRef],
        wumpus: Dict[Position, z3.BoolRef],
    ) -> Set[Position]:
        safe: Set[Position] = set()
        for position in pits:
            # Adds a pit in the position, and check if it is possible
            # Uses push and pop to save and restore the state
            solver.push()
            solver.add(pits[position])
            pit_possible = solver.check()
            solver.pop()
            if pit_possible != z3.unsat:
                continue

            # Same as above, but for the wumpus
            if self._wumpus_alive:
                solver.push()
                solver.add(wumpus[position])
                wumpus_possible = solver.check()
                solver.pop()
                if wumpus_possible != z3.unsat:
                    continue
            # If both are impossible, then the position is safe
            safe.add(position)
        return safe

    def _least_risky_frontier(
        self,
        solver: z3.Solver,
        pits: Dict[Position, z3.BoolRef],
        wumpus: Dict[Position, z3.BoolRef],
        paths: Dict[Position, List[Position]],
        safe: Set[Position],
    ) -> Optional[Position]:
        # List of candidates: unexplored cells adjacent to safe cells
        candidates = []
        seen_candidates: Set[Position] = set()
        for position in paths:
            for neighbor in self._adjacent(position):
                if (
                    neighbor not in safe
                    and neighbor not in self.visited
                    and neighbor not in seen_candidates
                ):
                    candidates.append(neighbor)
                    seen_candidates.add(neighbor)
        if not candidates:
            return None

        # Count how many models labeled the candidate as an hazard
        hazard_counts = {position: 0 for position in candidates}
        model_count = 0
        variables = list(pits.values()) + list(wumpus.values())

        # Loop until no valid solution is found
        while solver.check() == z3.sat:
            model = solver.model()
            model_count += 1
            for position in candidates:
                # If proposed solution has the position as an hazard, increment the count
                is_pit = z3.is_true(model.eval(pits[position], model_completion=True))
                is_wumpus = self._wumpus_alive and z3.is_true(
                    model.eval(wumpus[position], model_completion=True)
                )
                if is_pit or is_wumpus:
                    hazard_counts[position] += 1
            # Add a constraint so it avoids the same exact model
            solver.add(
                z3.Or(
                    [
                        variable != model.eval(variable, model_completion=True)
                        for variable in variables
                    ]
                )
            )

        # No valid model with current constraints, shouldn't happen
        if model_count == 0:
            raise RuntimeError("The Wumpus World constraints have no satisfying models.")
        # Return the position with the least hazards found
        return min(
            candidates,
            key=lambda position: (
                hazard_counts[position] / model_count,
                min(
                    len(path) + 1
                    for neighbor in self._adjacent(position)
                    if (path := paths.get(neighbor)) is not None
                ),
            ),
        )

    def _safe_paths(self, safe: Set[Position]) -> Dict[Position, List[Position]]:
        # Uses a BFS to find all the paths to the safe cells
        paths = {self.position: []}
        queue = deque([self.position])
        while queue:
            position = queue.popleft()
            for neighbor in self._adjacent(position):
                if neighbor in safe and neighbor not in paths:
                    paths[neighbor] = paths[position] + [neighbor]
                    queue.append(neighbor)
        return paths

    def _adjacent(self, position: Position) -> Tuple[Position, ...]:
        # Returns adjacent cells
        x, y = position
        neighbors = ((x + 1, y), (x, y - 1), (x - 1, y), (x, y + 1))
        return tuple(
            neighbor
            for neighbor in neighbors
            if 1 <= neighbor[0] <= self.width and 1 <= neighbor[1] <= self.height
        )

    def _action_toward(self, destination: Position) -> Action:
        # Returns the action needed to move to the selected target
        x, y = self.position
        dx = destination[0] - x
        dy = destination[1] - y
        target_direction = next(
            direction
            for direction, delta in self._DIRECTION_DELTAS.items()
            if delta == (dx, dy)
        )
        turn = (target_direction - self.direction) % 4
        if turn == 1:
            self.direction = Direction((self.direction + 1) % 4)
            return Action.TURN_RIGHT
        if turn == 2:
            self.direction = Direction((self.direction + 1) % 4)
            return Action.TURN_RIGHT
        if turn == 3:
            self.direction = Direction((self.direction - 1) % 4)
            return Action.TURN_LEFT
        self.position = destination
        return Action.MOVE_FORWARD
