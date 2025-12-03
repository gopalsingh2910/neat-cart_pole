import gym
from slimevolleygym import SlimeVolleyEnv

# function to create and return the slime volleyball environment
def make_env() -> gym.Env:
    print("---------- Creating SlimeVolley Environment ----------")
    return SlimeVolleyEnv()