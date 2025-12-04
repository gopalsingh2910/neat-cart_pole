import src.config as p
from src.neat import Neat
from util.evaluate import evaluate

def train():
    print('training initiated.....')
    
    neat = Neat()
    pop = neat.initialize_population()
    evaluate(pop)
    for iGen in p.maxGen:
        pop.evolve()
        evaluate(pop)


