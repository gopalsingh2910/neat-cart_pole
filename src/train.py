import src.config as p
from src.population import Population

def train():
    print('training of NEAT algorithm.....')

    pop = Population()
    pop.initialize()

    for gen in p.maxGen:
        print(f'Generation {gen+1}/{p.maxGen}')
        
        # Training logic would go here
        pop
