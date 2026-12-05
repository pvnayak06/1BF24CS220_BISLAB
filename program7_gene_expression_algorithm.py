"""
Program 7: Gene Expression Algorithm - discovering a formula for a target
Using the numbers 2, 7, 3, 9 and the operators + - *, evolve a formula
whose value is the target 42.
Structure follows Gene Expression Programming (Ferreira, 2001; Python package
geppy, Gao 2020): each chromosome is a fixed-length gene with a head
(operators or numbers) and a tail (numbers only).  The gene is EXPRESSED
into an expression tree by reading it level by level (K-expression).
"""
import random

# ---------- Step 1: Define the problem ----------
TARGET = 42
FUNCTIONS = ["+", "-", "*"]            # each needs 2 arguments
TERMINALS = [2, 7, 3, 9]               # numbers available

# ---------- Step 2: Initialize parameters ----------
POP_SIZE = 30
HEAD = 6
TAIL = HEAD * (2 - 1) + 1              # tail length = h * (n_max - 1) + 1 = 7
GENE_LENGTH = HEAD + TAIL
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
GENERATIONS = 100
TOURNAMENT = 3


# ---------- Step 3: Initialize population ----------
def random_gene():
    head = [random.choice(FUNCTIONS + TERMINALS) for _ in range(HEAD)]
    tail = [random.choice(TERMINALS) for _ in range(TAIL)]
    return head + tail


# ---------- Gene expression: gene -> expression tree ----------
def express(gene):
    """Read the gene level by level and build the expression tree."""
    nodes = [[symbol, []] for symbol in gene]        # [symbol, children]
    next_free = 1
    queue = [nodes[0]]
    while queue:
        node = queue.pop(0)
        if node[0] in FUNCTIONS:
            for _ in range(2):
                child = nodes[next_free]
                next_free += 1
                node[1].append(child)
                queue.append(child)
    return nodes[0]


def evaluate(node):
    symbol, children = node
    if symbol not in FUNCTIONS:
        return symbol
    a, b = evaluate(children[0]), evaluate(children[1])
    return a + b if symbol == "+" else a - b if symbol == "-" else a * b


def to_text(node):
    symbol, children = node
    if symbol not in FUNCTIONS:
        return str(symbol)
    left, right = to_text(children[0]), to_text(children[1])
    return "(" + left + " " + symbol + " " + right + ")"


# ---------- Step 4: Evaluate fitness ----------
def error(gene):
    return abs(evaluate(express(gene)) - TARGET)     # 0 means perfect match


# ---------- Step 5: Selection (tournament) ----------
def select(population):
    return min(random.sample(population, TOURNAMENT), key=error)


# ---------- Step 6: Crossover (one point) ----------
def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, GENE_LENGTH - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]


# ---------- Step 7: Mutation (head: anything, tail: numbers only) ----------
def mutate(gene):
    new = gene[:]
    for i in range(GENE_LENGTH):
        if random.random() < MUTATION_RATE:
            symbols = FUNCTIONS + TERMINALS if i < HEAD else TERMINALS
            new[i] = random.choice(symbols)
    return new


# ---------- Step 9: Iterate ----------
def gene_expression_algorithm():
    population = [random_gene() for _ in range(POP_SIZE)]
    best = min(population, key=error)[:]

    for gen in range(1, GENERATIONS + 1):
        current = min(population, key=error)
        if error(current) < error(best):
            best = current[:]

        new_population = [best[:]]                   # elitism
        while len(new_population) < POP_SIZE:
            c1, c2 = crossover(select(population), select(population))
            new_population.append(mutate(c1))
            new_population.append(mutate(c2))
        population = new_population[:POP_SIZE]

        tree = express(best)
        print(f"Generation {gen:2d} | Best: {to_text(tree)} = {evaluate(tree)} "
              f"| Error: {error(best)}")
        if error(best) == 0:
            break
    return best


# ---------- Step 10: Output the best solution ----------
if __name__ == "__main__":
    best = gene_expression_algorithm()
    tree = express(best)
    print("\nBest gene (chromosome):", " ".join(str(s) for s in best))
    print("Expressed formula     :", to_text(tree))
    print("Value of formula      :", evaluate(tree))
    print("Target                :", TARGET)
    print("Error                 :", error(best))
