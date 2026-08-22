import math
import random
from typing import Any, Dict, List

import numpy as np
from rlgym.api import ActionParser, AgentID, DoneCondition, ObsBuilder, RewardFunction, StateMutator
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState


OBS_SIZE = 31
ACTIONS = np.asarray([
    [1, 0, 0, 0, 0, 0, 0, 0],    # forward
    [-1, 0, 0, 0, 0, 0, 0, 0],   # reverse
    [1, -1, 0, 0, 0, 0, 0, 0],   # forward + left
    [1, 1, 0, 0, 0, 0, 0, 0],    # forward + right
    [0, 0, 0, 0, 0, 0, 0, 0],    # coast
    [-1, -1, 0, 0, 0, 0, 0, 0],   # reverse + left
    [-1, 1, 0, 0, 0, 0, 0, 0],   # reverse + right
    [1, -1, 0, 0, 0, 0, 0, 1],   # forward + left + powerslide
    [1, 1, 0, 0, 0, 0, 0, 1],    # forward + right + powerslide
    [1, 0, 0, 0, 0, 0, 1, 0],   # forward + boost
    [1, -1, 0, 0, 0, 0, 1, 0],   # forward + left + boost
    [1, 1, 0, 0, 0, 0, 1, 0],   # forward + right + boost
], dtype=np.float32)


def stage3_observation(car, ball):
    car_physics = car.physics
    car_pos = car_physics.position[:2]
    ball_pos = ball.position[:2]
    car_vel = car_physics.linear_velocity[:2]
    ball_vel = ball.linear_velocity[:2]
    forward = car_physics.forward[:2]
    forward = forward / max(float(np.linalg.norm(forward)), 1e-6)
    right = np.asarray([-forward[1], forward[0]], dtype=np.float32)
    relative = ball_pos - car_pos
    distance = float(np.linalg.norm(relative))
    direction = relative / max(distance, 1e-6)
    car_boost = car.boost_amount / 100.0
    relative_z = float(ball.position[2] - car_physics.position[2])
    return np.asarray([
        relative[0] / 4096, relative[1] / 5120, distance / 6500,
        np.dot(direction, forward), np.dot(direction, right),
        car_vel[0] / 2300, car_vel[1] / 2300,
        np.dot(car_vel, forward) / 2300, np.dot(car_vel, right) / 2300,
        ball_vel[0] / 6000, ball_vel[1] / 6000,
        forward[0], forward[1], car_pos[0] / 4096, car_pos[1] / 5120,
        car_boost,
        relative_z / 2044,
        car_physics.position[2] / 2044,
        ball.position[2] / 2044,
        car_physics.linear_velocity[2] / 2300,
        ball.linear_velocity[2] / 6000,
        car_physics.forward[2],
        car_physics.up[0], car_physics.up[1], car_physics.up[2],
        car_physics.angular_velocity[0] / math.pi,
        car_physics.angular_velocity[1] / math.pi,
        car_physics.angular_velocity[2] / math.pi,
        float(car.on_ground),
        float(car.has_jumped),
        float(car.has_double_jumped),
    ], dtype=np.float32)


class GroundActionParser(ActionParser):
    def get_action_space(self, agent):
        return "discrete", len(ACTIONS)

    def reset(self, agents, initial_state, shared_info):
        pass

    def parse_actions(self, actions, state, shared_info):
        return {agent: ACTIONS[int(action)] for agent, action in actions.items()}


class BallFollowerObs(ObsBuilder):
    def get_obs_space(self, agent):
        return "real", OBS_SIZE

    def reset(self, agents, initial_state, shared_info):
        pass

    def build_obs(self, agents, state, shared_info):
        return {
            agent: stage3_observation(state.cars[agent], state.ball)
            for agent in agents
        }


class RandomMovingBallAndCar(StateMutator):
    def __init__(
        self,
        minimum_ball_speed=0.0,
        maximum_ball_speed=300.0,
        stationary_probability=0.25,
        minimum_spawn_distance=900.0,
        maximum_spawn_distance=3500.0,
        ball_away_probability=0.0,
        minimum_car_speed=0.0,
        maximum_car_speed=0.0,
        car_away_probability=0.0,
    ):
        if minimum_ball_speed < 0:
            raise ValueError("minimum_ball_speed must be non-negative")
        if maximum_ball_speed < minimum_ball_speed:
            raise ValueError("maximum_ball_speed must be >= minimum_ball_speed")
        if not 0 <= stationary_probability <= 1:
            raise ValueError("stationary_probability must be between 0 and 1")
        if minimum_spawn_distance < 0:
            raise ValueError("minimum_spawn_distance must be non-negative")
        if maximum_spawn_distance < minimum_spawn_distance:
            raise ValueError("maximum_spawn_distance must be >= minimum_spawn_distance")
        if not 0 <= ball_away_probability <= 1:
            raise ValueError("ball_away_probability must be between 0 and 1")
        if minimum_car_speed < 0:
            raise ValueError("minimum_car_speed must be non-negative")
        if maximum_car_speed < minimum_car_speed:
            raise ValueError("maximum_car_speed must be >= minimum_car_speed")
        if not 0 <= car_away_probability <= 1:
            raise ValueError("car_away_probability must be between 0 and 1")
        self.minimum_ball_speed = minimum_ball_speed
        self.maximum_ball_speed = maximum_ball_speed
        self.stationary_probability = stationary_probability
        self.minimum_spawn_distance = minimum_spawn_distance
        self.maximum_spawn_distance = maximum_spawn_distance
        self.ball_away_probability = ball_away_probability
        self.minimum_car_speed = minimum_car_speed
        self.maximum_car_speed = maximum_car_speed
        self.car_away_probability = car_away_probability

    def apply(self, state, shared_info):
        ball_x = random.uniform(-3000, 3000)
        ball_y = random.uniform(-4000, 4000)
        state.ball.position = np.asarray([ball_x, ball_y, common_values.BALL_RESTING_HEIGHT], dtype=np.float32)
        reference_car_position = None
        for car in state.cars.values():
            angle = random.uniform(-math.pi, math.pi)
            distance = random.uniform(
                self.minimum_spawn_distance,
                self.maximum_spawn_distance,
            )
            car_x = float(np.clip(ball_x + math.cos(angle) * distance, -3500, 3500))
            car_y = float(np.clip(ball_y + math.sin(angle) * distance, -4500, 4500))
            car.physics.position = np.asarray([car_x, car_y, 17], dtype=np.float32)
            if reference_car_position is None:
                reference_car_position = car.physics.position[:2].copy()

            car_speed = random.uniform(self.minimum_car_speed, self.maximum_car_speed)
            if car_speed > 0 and random.random() < self.car_away_probability:
                car_direction = math.atan2(car_y - ball_y, car_x - ball_x)
            else:
                car_direction = random.uniform(-math.pi, math.pi)
            car.physics.euler_angles = np.asarray([0, car_direction, 0], dtype=np.float32)
            car.physics.linear_velocity = np.asarray(
                [
                    math.cos(car_direction) * car_speed,
                    math.sin(car_direction) * car_speed,
                    0.0,
                ],
                dtype=np.float32,
            )
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.boost_amount = 100
            car.on_ground = True
            car.has_jumped = False
            car.has_double_jumped = False

        if random.random() < self.stationary_probability:
            ball_speed = 0.0
        else:
            ball_speed = random.uniform(
                self.minimum_ball_speed,
                self.maximum_ball_speed,
            )

        if (
            reference_car_position is not None
            and random.random() < self.ball_away_probability
        ):
            ball_direction = math.atan2(
                ball_y - reference_car_position[1],
                ball_x - reference_car_position[0],
            )
        else:
            ball_direction = random.uniform(-math.pi, math.pi)

        state.ball.linear_velocity = np.asarray(
            [
                math.cos(ball_direction) * ball_speed,
                math.sin(ball_direction) * ball_speed,
                0.0,
            ],
            dtype=np.float32,
        )
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)


class TouchCondition(DoneCondition):
    def reset(self, agents, initial_state, shared_info):
        pass

    def is_done(self, agents, state, shared_info):
        return {agent: state.cars[agent].ball_touches > 0 for agent in agents}


class FollowAndTouchReward(RewardFunction):
    def reset(self, agents, initial_state, shared_info):
        self.previous = {agent: self.distance(agent, initial_state) for agent in agents}

    @staticmethod
    def distance(agent, state):
        return float(np.linalg.norm(state.ball.position[:2] - state.cars[agent].physics.position[:2]))

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            distance = self.distance(agent, state)
            progress = (self.previous.get(agent, distance) - distance) / 100.0
            touch = state.cars[agent].ball_touches > 0
            rewards[agent] = progress + (100.0 if touch else -0.002)
            self.previous[agent] = distance
        return rewards


def build_env(
    action_repeat=8,
    minimum_ball_speed=0.0,
    maximum_ball_speed=300.0,
    stationary_probability=0.25,
    minimum_spawn_distance=900.0,
    maximum_spawn_distance=3500.0,
    ball_away_probability=0.0,
    minimum_car_speed=0.0,
    maximum_car_speed=0.0,
    car_away_probability=0.0,
    timeout_seconds=20.0,
):
    from rlgym.api import RLGym
    from rlgym.rocket_league.action_parsers import RepeatAction
    from rlgym.rocket_league.done_conditions import TimeoutCondition
    from rlgym.rocket_league.sim import RocketSimEngine
    from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence
    from rlgym_ppo.util import RLGymV2GymWrapper

    env = RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=0),
            RandomMovingBallAndCar(
                minimum_ball_speed=minimum_ball_speed,
                maximum_ball_speed=maximum_ball_speed,
                stationary_probability=stationary_probability,
                minimum_spawn_distance=minimum_spawn_distance,
                maximum_spawn_distance=maximum_spawn_distance,
                ball_away_probability=ball_away_probability,
                minimum_car_speed=minimum_car_speed,
                maximum_car_speed=maximum_car_speed,
                car_away_probability=car_away_probability,
            ),
        ),
        obs_builder=BallFollowerObs(),
        action_parser=RepeatAction(GroundActionParser(), repeats=action_repeat),
        reward_fn=FollowAndTouchReward(),
        termination_cond=TouchCondition(),
        truncation_cond=TimeoutCondition(timeout_seconds=timeout_seconds),
        transition_engine=RocketSimEngine(),
    )
    return RLGymV2GymWrapper(env)
