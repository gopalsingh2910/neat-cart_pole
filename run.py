from src.neat import Neat

if __name__ == "__main__":
    neat = Neat()
    err = neat.train()
    net, _, _ = neat.test()
    net.display()
    neat.run(net)
    