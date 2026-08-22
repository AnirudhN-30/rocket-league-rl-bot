from pathlib import Path

import numpy as np
from rlbot.agents.base_agent import BaseAgent, SimpleControllerState

from policy import ACTION_REPEAT_TICKS, PolicyRunner, build_obs, controls_from_action
from control_scheme import legacy_index_to_multidiscrete


class BallFollowerBot(BaseAgent):
    def initialize_agent(self):
        if "stage 3b" in self.name.lower():
            checkpoint_folder = "stage-03b-multidiscrete-ground"
        elif "stage 3a" in self.name.lower():
            checkpoint_folder = "stage-03a-3d-observations"
        else:
            checkpoint_folder = (
                "stage-02c-transfer"
                if "transfer" in self.name.lower()
                else "stage-02c-scratch"
            )
        self.runner = PolicyRunner(
            Path(__file__).resolve().parent.parent,
            checkpoint_folder,
        )
        self.ticks_left = 0
        self.controls = SimpleControllerState()
        if self.runner.policy is None:
            self.logger.warning("Using heuristic until training completes: %s", self.runner.error)
        else:
            self.logger.info(
                "Loaded %s checkpoint %s",
                checkpoint_folder,
                self.runner.checkpoint.name,
            )

    def get_output(self, packet):
        car = packet.game_cars[self.index]
        ball = packet.game_ball
        observation = build_obs(car, ball)

        if self.ticks_left <= 0:
            if self.runner.policy is not None:
                action = self.runner.act(observation)
            else:
                # Observation indices 3 and 4 are forward/right alignment to the ball.
                ahead, right = float(observation[3]), float(observation[4])
                if ahead < -0.65:
                    action = 1
                elif right < -0.08:
                    action = 2
                elif right > 0.08:
                    action = 3
                else:
                    action = 0
                action = legacy_index_to_multidiscrete(action)
            self.controls = controls_from_action(action)
            self.ticks_left = ACTION_REPEAT_TICKS
        self.ticks_left -= 1
        return self.controls
