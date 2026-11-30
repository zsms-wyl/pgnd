"""接触状态机：把几何接近、夹爪闭合和工具运动变成离散接触状态。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Sequence


class ContactState(str, Enum):
    FREE = "free"
    NEAR = "near"
    STICK = "stick"
    SLIP = "slip"
    RELEASED = "released"


@dataclass(frozen=True)
class ContactConfig:
    enter_distance_m: float = 0.008
    leave_distance_m: float = 0.010
    close_threshold: float = 0.35
    open_threshold: float = 0.65
    slip_step_m: float = 0.0015
    restick_step_m: float = 0.0004

    def __post_init__(self) -> None:
        if not 0 < self.enter_distance_m < self.leave_distance_m:
            raise ValueError("接近/离开距离必须满足 0 < enter < leave")
        if not 0 <= self.close_threshold < self.open_threshold <= 1:
            raise ValueError("开合阈值必须满足 0 <= close < open <= 1")
        if not 0 <= self.restick_step_m < self.slip_step_m:
            raise ValueError("滑移阈值必须满足 0 <= restick < slip")


@dataclass(frozen=True)
class ContactObservation:
    distance_m: float
    openness: float
    tool_step_m: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.distance_m, self.openness, self.tool_step_m)):
            raise ValueError("接触观测必须是有限数")
        if self.distance_m < 0 or self.tool_step_m < 0:
            raise ValueError("距离和步长必须非负")
        if not 0 <= self.openness <= 1:
            raise ValueError("openness 必须在 [0, 1]")


class ContactStateMachine:
    """带距离、开合和滑移滞回的确定性状态机。"""

    def __init__(
        self,
        config: ContactConfig | None = None,
        initial_state: ContactState = ContactState.FREE,
    ) -> None:
        self.config = config or ContactConfig()
        self.state = initial_state

    def reset(self) -> None:
        self.state = ContactState.FREE

    def update(self, observation: ContactObservation) -> ContactState:
        c = self.config
        s = self.state
        near = observation.distance_m <= c.enter_distance_m
        far = observation.distance_m >= c.leave_distance_m
        closed = observation.openness <= c.close_threshold
        opened = observation.openness >= c.open_threshold

        if s is ContactState.FREE:
            if near:
                s = ContactState.STICK if closed else ContactState.NEAR
        elif s is ContactState.NEAR:
            if far:
                s = ContactState.FREE
            elif closed:
                s = ContactState.STICK
        elif s is ContactState.STICK:
            if opened:
                s = ContactState.RELEASED
            elif observation.tool_step_m >= c.slip_step_m:
                s = ContactState.SLIP
        elif s is ContactState.SLIP:
            if opened:
                s = ContactState.RELEASED
            elif closed and observation.tool_step_m <= c.restick_step_m:
                s = ContactState.STICK
        elif s is ContactState.RELEASED:
            if far:
                s = ContactState.FREE
            elif near and closed:
                s = ContactState.STICK
            elif near:
                s = ContactState.NEAR

        self.state = s
        return s


def infer_contact_schedule(
    observations: Sequence[ContactObservation],
    config: ContactConfig | None = None,
) -> list[ContactState]:
    machine = ContactStateMachine(config)
    return [machine.update(observation) for observation in observations]
