import numpy as np
import config as p
import gymnasium as gym

# util/eval.py (top-level)
import numpy as np
import gymnasium as gym
import config as p

def get_reward(wMatrix, seed=None):
    env = gym.make('CartPole-v0')
    if seed is not None:
        obs, _ = env.reset(seed=seed)
    else:
        obs, _ = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        action = feed_forward(wMatrix, obs)  # must return 0/1 (discrete)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
    env.close()
    return total_reward

def feed_forward(wMatrix, state):
    """Feed inputs through the neural network to get an action."""
    nNode = wMatrix.shape[0]
    inputs = np.r_([state, 1.0, np.zeros(nNode - p.nInp - 1)])
    for i in range(p.nInp + 1, nNode):
        inputs[i] = np.tanh(np.dot(wMatrix[:, i], inputs))
    output_values = inputs[-p.nOut:]
    action = int(output_values[0] > 0)  # Binary action for CartPole
    return action


    