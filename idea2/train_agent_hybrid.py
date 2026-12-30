import gymnasium as gym
import numpy as np
import argparse
import os

# ================= POLICY =================
def policy_action(params, observation):
    observation = np.clip(observation, -1, 1)

    # 🔥 UPDATED SHAPES
    W1 = params[:128].reshape(8,16)
    b1 = params[128:144]

    W2 = params[144:208].reshape(16,4)
    b2 = params[208:212]

    h = np.tanh(np.dot(observation, W1) + b1)
    logits = np.dot(h, W2) + b2

    return np.argmax(logits)


# ================= EVALUATION =================
def evaluate_policy(params, episodes):
    total_reward = 0.0
    for _ in range(episodes):
        env = gym.make("LunarLander-v3")
        obs, _ = env.reset()
        done = False
        ep_reward = 0

        while not done:
            action = policy_action(params, obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        env.close()
        total_reward += ep_reward

    return total_reward / episodes


# ================= GA OPERATORS =================
def simulated_binary_crossover(p1, p2, eta_c=15):
    child = np.empty_like(p1)
    for i in range(len(p1)):
        u = np.random.rand()
        if u <= 0.5:
            beta = (2*u)**(1/(eta_c+1))
        else:
            beta = (1/(2*(1-u)))**(1/(eta_c+1))
        child[i] = 0.5*((1+beta)*p1[i] + (1-beta)*p2[i])
    return child


def polynomial_mutation(child, rate=0.1):
    for i in range(len(child)):
        if np.random.rand() < rate:
            child[i] += np.random.randn()*0.5
    return child


# ================= PSO =================
def pso_refine(population, iterations=15, global_gen=0, max_gen=150, best_reward=-np.inf, filename=None):

    particles = []

    particles.extend(population[:10])

    idx = np.random.choice(range(10,20), 5, replace=False)
    for i in idx:
        particles.append(population[i])

    idx = np.random.choice(range(20,100), 5, replace=False)
    for i in idx:
        particles.append(population[i])

    particles = np.array(particles)
    velocities = np.random.randn(*particles.shape) * 0.1

    pbest = particles.copy()
    pbest_scores = np.array([evaluate_policy(p, 8) for p in particles])

    gbest = pbest[np.argmax(pbest_scores)].copy()

    global_decay = 1 - (global_gen / max_gen)
    
    add_candidates = []
    for it in range(iterations):

        iter_decay = 1 - (it / iterations)

        w = 0.9 * global_decay * iter_decay

        c1 = 1.2 * iter_decay * global_decay
        c2 = 2.2 * (1 - iter_decay*0.5)

        for i in range(len(particles)):
            r1, r2 = np.random.rand(), np.random.rand()

            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest[i] - particles[i])
                + c2 * r2 * (gbest - particles[i])
            )

            particles[i] = np.clip(particles[i] + velocities[i], -5, 5)

        scores = np.array([evaluate_policy(p, 8) for p in particles])

        for i in range(len(particles)):
            if scores[i] > pbest_scores[i]:
                pbest[i] = particles[i].copy()
                pbest_scores[i] = scores[i]

        gbest = pbest[np.argmax(pbest_scores)].copy()

        # 🔥 PSO SAVE
        if filename is not None:
            candidate_score = np.max(pbest_scores)

            if candidate_score > best_reward:
                # only now do expensive eval
                gbest_score = evaluate_policy(gbest, 50)

                if gbest_score > best_reward:
                    best_reward = gbest_score
                    np.save(filename, gbest)
                    add_candidates.append(gbest)
                    print(f"🚀 PSO FOUND NEW BEST: {best_reward:.2f}")

    return particles, pbest_scores, best_reward, add_candidates


# ================= MAIN =================
def genetic_algorithm(filename, population_size=100, generations=700):

    # 🔥 UPDATED SIZE
    gene_size = 212
    num_elites = 10

    best_params = None
    best_reward = -np.inf

    if os.path.exists(filename):
        best_params = np.load(filename)
        best_reward = evaluate_policy(best_params, 50)
        print("Loaded best:", best_reward)

    population = np.random.randn(population_size, gene_size)

    if best_params is not None:
        population[0] = best_params.copy()

    for gen in range(generations):

        if gen < 60:
            episodes = 6
        elif gen < 140:
            episodes = 10
        elif gen < 200:
            episodes = 15
        else:
            episodes = 25

        fitness = np.array([evaluate_policy(ind, episodes) for ind in population])

        idx = fitness.argsort()[::-1]
        population = population[idx]
        fitness = fitness[idx]

        current_best = population[0]
        real_score = evaluate_policy(current_best, 50)

        if real_score > 288:
            real_score = evaluate_policy(current_best, 150)
            best_reward = evaluate_policy(best_params, 150)
        
        if real_score > best_reward:
            best_reward = real_score
            best_params = current_best.copy()
            np.save(filename, best_params)
            print(f"🔥 SAVED NEW BEST: {best_reward:.2f}")

        print(f"Gen {gen+1}: train={fitness[0]:.2f} real={real_score:.2f}")

        mutation_rate = max(0.01, 0.15*(1 - gen/generations)**2)

        elites = population[:num_elites]

        # ===== PSO =====
        if (gen < 100 and gen % 10 == 0) or (gen <= 200 and gen >= 100 and gen % 5 == 0) or (gen >= 200 and gen % 3 == 0):

            iters = 15 if gen < 100 else 25
            tbest = evaluate_policy(best_params, 150)
            refined, scores, best_reward, add_candidates = pso_refine(
                population,
                iters,
                gen,
                generations,
                tbest,
                filename
            )

            if gen < 100:
                top_idx = np.argsort(scores)[::-1][:5]
            elif gen >= 100 and gen <= 200:
                top_idx = np.argsort(scores)[::-1][:7]
            else:
                top_idx = np.argsort(scores)[::-1][:10]

            top_pso = [refined[i] for i in top_idx]

            combined = list(population) + top_pso + add_candidates
            combined_scores = [evaluate_policy(ind, episodes) for ind in combined]

            idx = np.argsort(combined_scores)[::-1]
            population = np.array([combined[i] for i in idx[:population_size]])

        # ===== NEW POP =====
        new_pop = []
        new_pop.extend(elites)

        sigma = max(0.005, 0.1*(1 - gen/generations)**2)

        for _ in range(10):
            p1, p2 = elites[np.random.choice(num_elites, 2)]
            child = simulated_binary_crossover(p1,p2)
            child = polynomial_mutation(child, mutation_rate)

            if gen > 200:
                child += np.random.normal(0, sigma*0.3, size=child.shape)
            else:
                child += np.random.normal(0, sigma, size=child.shape)

            new_pop.append(np.clip(child, -5,5))

        for _ in range(10):
            p1 = elites[np.random.randint(num_elites)]
            p2 = population[np.random.randint(num_elites, population_size)]
            child = simulated_binary_crossover(p1,p2)
            child = polynomial_mutation(child, mutation_rate)
            child += np.random.normal(0, sigma, size=child.shape)
            new_pop.append(np.clip(child, -5,5))

        while len(new_pop) < population_size:
            p1 = population[np.random.randint(num_elites, population_size)]
            p2 = population[np.random.randint(num_elites, population_size)]
            child = simulated_binary_crossover(p1,p2)
            child = polynomial_mutation(child, mutation_rate)
            child += np.random.normal(0, sigma, size=child.shape)
            new_pop.append(np.clip(child, -5,5))

        population = np.array(new_pop)

    return best_params


# ================= MAIN =================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--filename", type=str, default="best_policy.npy")
    args = parser.parse_args()

    if args.train:
        genetic_algorithm(args.filename)