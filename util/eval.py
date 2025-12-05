import numpy as np
import src.config as p
import gymnasium as gym

def get_reward(wMatrix, seed=None, view=False):
    if view:
        env = gym.make(p.task, render_mode='human')
    else:
        env = gym.make(p.task)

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
    # np.r_ is index-like syntax, not a callable: use np.r_[a, b, c]
    inputs = np.r_[state, 1.0, np.zeros(nNode - p.nInp - 1)]
    for i in range(p.nInp + 1, nNode):
        inputs[i] = np.tanh(np.dot(wMatrix[:, i], inputs))
    output_values = inputs[-p.nOut:]
    action = int(output_values[0] > 0)
    return action


    