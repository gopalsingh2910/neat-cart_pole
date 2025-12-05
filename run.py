from src.neat import Neat

if __name__ == "__main__":
    neat = Neat()
    err = neat.train(seed=9012)
    net, _, _ = neat.test()
    neat.run(net)
    