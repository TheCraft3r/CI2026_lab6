from typing import Dict, List, Optional, Set, Tuple

import z3

from wumpus_solver import Z3WumpusAgent
from wumpus_world import Position


class PersistentZ3WumpusAgent(Z3WumpusAgent):
    # Modified agent that uses a single instance of the solver

    def reset(self) -> None:
        super().reset()
        # builds only one solver at reset
        (
            self._episode_solver,
            self._episode_pits,
            self._episode_wumpus,
        ) = super()._build_solver()
        self._processed_observation_count = 0

    def _build_solver(
        self,
    ) -> Tuple[z3.Solver, Dict[Position, z3.BoolRef], Dict[Position, z3.BoolRef]]:
        # updates the solver with new observations instead of rebuilding it
        new_observations = self._observations[self._processed_observation_count :]
        for observation in new_observations:
            self._add_observation_constraint(observation)
        self._processed_observation_count = len(self._observations)
        return self._episode_solver, self._episode_pits, self._episode_wumpus

    def _add_observation_constraint(
        self,
        observation: Tuple[Position, bool, bool, bool],
    ) -> None:
        # adds constraints from previous observations
        position, breeze, stench, wumpus_alive = observation
        adjacent = self._adjacent(position)
        nearby_pits = (
            z3.Or([self._episode_pits[neighbor] for neighbor in adjacent])
            if adjacent
            else z3.BoolVal(False)
        )
        self._episode_solver.add(nearby_pits == z3.BoolVal(breeze))

        if wumpus_alive:
            nearby_wumpus = (
                z3.Or([self._episode_wumpus[neighbor] for neighbor in adjacent])
                if adjacent
                else z3.BoolVal(False)
            )
            self._episode_solver.add(nearby_wumpus == z3.BoolVal(stench))

    def _least_risky_frontier(
        self,
        solver: z3.Solver,
        pits: Dict[Position, z3.BoolRef],
        wumpus: Dict[Position, z3.BoolRef],
        paths: Dict[Position, List[Position]],
        safe: Set[Position],
    ) -> Optional[Position]:
        # saves state to avoid statement corruption when testing solutions
        solver.push()
        try:
            return super()._least_risky_frontier(solver, pits, wumpus, paths, safe)
        finally:
            solver.pop()
