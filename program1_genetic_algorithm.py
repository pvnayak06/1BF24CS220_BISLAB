"""
Program 1: Genetic Algorithm - Lemonade stand pricing
Find the price per cup (Rs 0 to 31) that gives the maximum profit.
  profit = (price - cost) * cups_sold,  cups_sold = 100 - 5 * price
Structure follows the GA of EvoloPy (Faris et al., 2016):
roulette-wheel selection, one-point crossover, mutation, elitism.
"""
import random

# ---------- Step 1: Define the problem ----------
COST = 4
CHROM_LENGTH = 5                      # 5 bits -> price 0 to 31


def decode(chromosome):
    return int("".join(map(str, chromosome)), 2)


def fitness(chromosome):
    price = decode(chromosome)
    cups_sold = max(0, 100 - 5 * price)
    return max(0, (price - COST) * cups_sold)       # profit, losses ignored


# ---------- Step 2: Initialize parameters ----------
POP_SIZE = 20
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
GENERATIONS = 30
ELITISM = 2                           # best individuals copied unchanged


# ---------- Step 3: Create initial population ----------
def create_population():
    return [[random.randint(0, 1) for _ in range(CHROM_LENGTH)]
            for _ in range(POP_SIZE)]


# ---------- Step 5: Selection (roulette wheel) ----------
def roulette_select(population, scores):
    total = sum(scores)
    if total == 0:
        return random.choice(population)
    pick = random.uniform(0, total)
    running = 0
    for individual, score in zip(population, scores):
        running += score
        if running >= pick:
            return individual
    return population[-1]


# ---------- Step 6: Crossover (one point) ----------
def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, CHROM_LENGTH - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]


# ---------- Step 7: Mutation (bit flip) ----------
def mutate(chromosome):
    return [1 - bit if random.random() < MUTATION_RATE else bit
            for bit in chromosome]


# ---------- Step 8: Iteration ----------
def genetic_algorithm():
    population = create_population()
    best = max(population, key=fitness)[:]

    for gen in range(1, GENERATIONS + 1):
        # Step 4: evaluate fitness
        scores = [fitness(c) for c in population]
        current = max(population, key=fitness)
        if fitness(current) > fitness(best):
            best = current[:]

        # Elitism: keep the best individuals
        ranked = sorted(population, key=fitness, reverse=True)
        new_population = [c[:] for c in ranked[:ELITISM]]

        while len(new_population) < POP_SIZE:
            p1 = roulette_select(population, scores)
            p2 = roulette_select(population, scores)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1))
            new_population.append(mutate(c2))
        population = new_population[:POP_SIZE]

        print(f"Generation {gen:2d} | Best price so far: Rs {decode(best):2d} "
              f"| Profit: Rs {fitness(best)}")
    return best


# ---------- Step 9: Output the best solution ----------
if __name__ == "__main__":
    best = genetic_algorithm()
    price = decode(best)
    print("\nBest chromosome :", "".join(map(str, best)))
    print("Best price      : Rs", price)
    print("Cups sold       :", max(0, 100 - 5 * price))
    print("Maximum profit  : Rs", fitness(best))
