import gym
import numpy as np


class RLGymV2MultiDiscreteWrapper:
    """RLGym v2 wrapper with explicit support for MultiDiscrete actions."""

    def __init__(self, rlgym_env):
        self.rlgym_env = rlgym_env
        self.agent_map = {}
        self.obs_buffer = np.zeros(1)
        print("WARNING: CALLING ENV.RESET() ONE EXTRA TIME TO DETERMINE STATE AND ACTION SPACES")
        obs_dict = rlgym_env.reset()
        obs_list = list(obs_dict.values())
        action_spec = list(rlgym_env.action_spaces.values())[0][1]
        observation_spec = list(rlgym_env.observation_spaces.values())[0][1]

        self.action_space = gym.spaces.MultiDiscrete(np.asarray(action_spec, dtype=np.int64))
        if isinstance(observation_spec, int) and observation_spec > 0:
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(observation_spec,)
            )
        elif obs_list:
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=np.shape(obs_list[0])
            )
        else:
            self.observation_space = None

    def reset(self):
        self.agent_map.clear()
        obs_dict = self.rlgym_env.reset()
        self.obs_buffer = np.asarray(list(obs_dict.values()))
        for index, agent_id in enumerate(obs_dict):
            self.agent_map[index] = agent_id
        return self.obs_buffer

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64)
        action_dict = {
            self.agent_map[index]: actions[index]
            for index in range(len(actions))
        }
        obs, rewards, terminated, truncated = self.rlgym_env.step(action_dict)
        reward_list = []
        done = False
        timed_out = False
        for index, (agent_id, agent_obs) in enumerate(obs.items()):
            self.obs_buffer[index] = agent_obs
            reward_list.append(rewards[agent_id])
            done = done or terminated[agent_id]
            timed_out = timed_out or truncated[agent_id]
        return self.obs_buffer, reward_list, done, timed_out, {"state": self.rlgym_env.state}

    def render(self):
        self.rlgym_env.render()

    def close(self):
        self.rlgym_env.close()
