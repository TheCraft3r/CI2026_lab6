# Wumpus world

from dataclasses import dataclass
from enum import Enum, IntEnum, auto
import random
from typing import Dict, FrozenSet, Optional, Tuple


Position = Tuple[int, int]


class Action(Enum):
    MOVE_FORWARD = auto()
    TURN_LEFT = auto()
    TURN_RIGHT = auto()
    GRAB = auto()
    SHOOT = auto()
    CLIMB = auto()


class Direction(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


@dataclass(frozen=True)
class Percept:
    stench: bool
    breeze: bool
    glitter: bool
    bump: bool = False
    scream: bool = False


@dataclass(frozen=True)
class WorldMap:
    width: int
    height: int
    start: Position
    wumpus: Position
    pits: FrozenSet[Position]
    gold: Position

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Map dimensions must be positive.")

        occupied = [self.start, self.wumpus, self.gold] + list(self.pits)
        if any(not self.in_bounds(position) for position in occupied):
            raise ValueError("All map objects must be within the map boundaries.")
        if self.start in self.pits or self.start == self.wumpus:
            raise ValueError("The start position cannot contain a hazard.")
        if self.wumpus in self.pits:
            raise ValueError("The Wumpus cannot share a position with a pit.")
        if self.gold in self.pits or self.gold == self.wumpus:
            raise ValueError("The gold cannot share a position with a hazard.")

    def in_bounds(self, position: Position) -> bool:
        x, y = position
        return 1 <= x <= self.width and 1 <= y <= self.height


@dataclass
class AgentState:
    position: Position
    direction: Direction = Direction.EAST
    has_gold: bool = False
    arrow_available: bool = True
    alive: bool = True


@dataclass(frozen=True)
class Rewards:
    step: int = -1
    death: int = -1000
    successful_exit: int = 1000
    shoot: int = -10


class WumpusWorld:
    """Deterministic world with local percepts and a reset/step interface."""

    _DIRECTION_DELTAS: Dict[Direction, Position] = {
        Direction.NORTH: (0, 1),
        Direction.EAST: (1, 0),
        Direction.SOUTH: (0, -1),
        Direction.WEST: (-1, 0),
    }

    def __init__(self, world_map: WorldMap, rewards: Rewards = Rewards()) -> None:
        self._map = world_map
        self.rewards = rewards
        self._state = AgentState(position=world_map.start)
        self._wumpus_alive = True
        self._terminated = False
        self._bump = False
        self._scream = False

    @staticmethod
    def lab_map() -> WorldMap:
        """Return the original map, using 1-based coordinates."""
        return WorldMap(
            width=4,
            height=4,
            start=(1, 1),
            wumpus=(3, 1),
            pits=frozenset({(1, 3), (3, 3), (4, 4)}),
            gold=(3, 2),
        )

    @staticmethod
    def randomized_map() -> WorldMap:
        """Return a randomized 4x4 map with a safe start and non-overlapping objects."""
        start = (1, 1)
        available_positions = [
            (x, y)
            for x in range(1, 5)
            for y in range(1, 5)
            if (x, y) != start
        ]
        wumpus, *pit_positions, gold = random.sample(available_positions, 5)
        return WorldMap(
            width=4,
            height=4,
            start=start,
            wumpus=wumpus,
            pits=frozenset(pit_positions),
            gold=gold,
        )

    def print_world(self) -> None:
        """Print the full map, including objects hidden from the agent."""
        print("    " + " ".join(f"{x:^5}" for x in range(1, self._map.width + 1)))
        for y in range(self._map.height, 0, -1):
            cells = []
            for x in range(1, self._map.width + 1):
                position = (x, y)
                symbols = []
                if position == self._map.start:
                    symbols.append("S")
                if position == self._map.wumpus:
                    symbols.append("W")
                if position in self._map.pits:
                    symbols.append("P")
                if position == self._map.gold:
                    symbols.append("G")
                if position == self._state.position:
                    symbols.append("A")
                cells.append("/".join(symbols) or ".")
            print(f"{y:>2} |" + "|".join(f"{cell:^5}" for cell in cells) + "|")
        print("Legend: S=start, A=agent, P=pit, W=Wumpus, G=gold")

    def reset(self) -> Percept:
        self._state = AgentState(position=self._map.start)
        self._wumpus_alive = True
        self._terminated = False
        self._bump = False
        self._scream = False
        return self.percept()

    def percept(self) -> Percept:
        adjacent = self._adjacent_positions(self._state.position)
        return Percept(
            stench=self._wumpus_alive and self._map.wumpus in adjacent,
            breeze=any(position in self._map.pits for position in adjacent),
            glitter=not self._state.has_gold and self._state.position == self._map.gold,
            bump=self._bump,
            scream=self._scream,
        )

    def step(self, action: Action) -> Tuple[Percept, int, bool, Dict[str, bool]]:
        if self._terminated:
            raise RuntimeError("The episode has terminated; call reset() before stepping.")
        if not isinstance(action, Action):
            raise TypeError("action must be an Action value.")

        reward = self.rewards.step
        self._bump = False
        self._scream = False

        if action == Action.TURN_LEFT:
            self._state.direction = Direction((self._state.direction - 1) % 4)
        elif action == Action.TURN_RIGHT:
            self._state.direction = Direction((self._state.direction + 1) % 4)
        elif action == Action.MOVE_FORWARD:
            self._move_forward()
            if self._state.position in self._map.pits or (
                self._wumpus_alive and self._state.position == self._map.wumpus
            ):
                self._state.alive = False
                self._terminated = True
                reward += self.rewards.death
        elif action == Action.GRAB:
            if not self._state.has_gold and self._state.position == self._map.gold:
                self._state.has_gold = True
        elif action == Action.SHOOT:
            if self._state.arrow_available:
                self._state.arrow_available = False
                reward += self.rewards.shoot
                if self._shoot_hits_wumpus():
                    self._wumpus_alive = False
                    self._scream = True
        elif (
            action == Action.CLIMB
            and self._state.position == self._map.start
            and self._state.has_gold
        ):
            self._terminated = True
            reward += self.rewards.successful_exit

        won = self._terminated and self._state.alive and self._state.has_gold
        return self.percept(), reward, self._terminated, {"won": won}

    def _move_forward(self) -> None:
        dx, dy = self._DIRECTION_DELTAS[self._state.direction]
        x, y = self._state.position
        destination = (x + dx, y + dy)
        if self._map.in_bounds(destination):
            self._state.position = destination
        else:
            self._bump = True

    def _shoot_hits_wumpus(self) -> bool:
        if not self._wumpus_alive:
            return False
        dx, dy = self._DIRECTION_DELTAS[self._state.direction]
        x, y = self._state.position
        while True:
            x += dx
            y += dy
            position = (x, y)
            if not self._map.in_bounds(position):
                return False
            if position == self._map.wumpus:
                return True

    def _adjacent_positions(self, position: Position) -> Tuple[Position, ...]:
        x, y = position
        neighbors = (
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1),
        )
        return tuple(neighbor for neighbor in neighbors if self._map.in_bounds(neighbor))
