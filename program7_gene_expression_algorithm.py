import random
print("Name: Pracheth Vikas Nayak   USN: 1BF24CS220")

EVENTS = ["Math Competition", "Science Exhibition", "Quiz Competition", "Sports Event"]
SLOTS = ["9:00 - 10:00", "10:00 - 11:00", "11:00 - 12:00", "12:00 - 13:00"]

N = 10
GENES = 4
NUM_SLOTS = 4
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
GENERATIONS = 30

def penalty(chromosome):
    return GENES - len(set(chromosome))

def create_chromosome():
    return [random.randint(0, NUM_SLOTS - 1) for _ in range(GENES)]

def select_parent(population):
    a, b = random.sample(population, 2)
    return a[:] if penalty(a) <= penalty(b) else b[:]

def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, GENES - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]

def mutate(chromosome):
    for i in range(GENES):
        if random.random() < MUTATION_RATE:
            chromosome[i] = random.randint(0, NUM_SLOTS - 1)
    return chromosome

def gene_expression():
    population = [create_chromosome() for _ in range(N)]
    best = min(population, key=penalty)[:]
    for gen in range(1, GENERATIONS + 1):
        new_population = [best[:]]
        while len(new_population) < N:
            p1 = select_parent(population)
            p2 = select_parent(population)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1))
            if len(new_population) < N:
                new_population.append(mutate(c2))
        population = new_population
        current = min(population, key=penalty)
        if penalty(current) < penalty(best):
            best = current[:]
        print(f"Generation {gen:2d} | Best chromosome: {best} | Penalty: {penalty(best)}")
        if penalty(best) == 0:
            break
    return best

best = gene_expression()

print("\nBest chromosome :", best)
print("Penalty         :", penalty(best))
print("\nFinal timetable:")
for event, gene in sorted(zip(EVENTS, best), key=lambda x: x[1]):
    print(f"  {SLOTS[gene]:15s} -> {event}")
