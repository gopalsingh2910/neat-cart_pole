import src.config as p
from src.population import Population

class Neat:
    def __init__(self):
        self.population = Population()
        self.population.initialize()
        self.population.evaluate()
        pass

    def train(self):
        print('training initiated.....')
        for gen in range(p.maxGen):
            self.population.evolve()
            self.population.evaluate()
            print(f'Generation {gen+1}/{p.maxGen} complete.')
        print('Training complete.')
        pass

    def test(self):
        print('testing initiated.....')
        pass



