import numpy as np
import pickle
import os
import copy
from envpong import PongEnv
from bot import BotNN, BotRightTracking, PongLogic, BotRightHeuristic

# GA Parameters
POPULATION_SIZE = 55
GENERATIONS = 333
MUTATION_RATE = 0.21
MUTATION_SCALE = 0.3
ELITISM_COUNT = 3
STEPS_PER_GAME = 3000  # Limit game length to speed up training

def evaluate_bot(bot, env):
    """
    Evaluates a single bot by playing a game against a random opponent.
    Returns the fitness score (e.g., score difference).
    """
    opponent = BotRightHeuristic(env)
    
    # Reset environment
    obs, info = env.reset()
    bot.observe(obs)
    opponent.observe(obs)
    
    total_reward = 0
    
    for _ in range(STEPS_PER_GAME):
        action_p1 = bot.act()
        action_p2 = opponent.act()
        
        obs, reward, done, truncated, info = env.step(action_p1, action_p2)
        
        bot.observe(obs)
        opponent.observe(obs)
        
        # Reward is score diff (p1 - p2). 
        # We want to maximize this.
        # We can also add a small reward for surviving (not losing).
        # But the environment reward is already score difference.
        total_reward += reward
        
        if done or truncated:
            break
            
    # Fitness is the total accumulated reward (score difference over time)
    # Or just final score difference? 
    # The env reward is (p1_score - p2_score) at every step? 
    # Let's check envpong.py: 
    # reward = self.game.states[-1].player1Score - self.game.states[-1].player2Score
    # This is the CURRENT score difference. It's not a delta.
    # So summing it up is weird. We should just take the final score difference.
    
    final_score_p1 = env.game.states[-1].player1Score
    final_score_p2 = env.game.states[-1].player2Score
    
    fitness = final_score_p1 - final_score_p2
    
    # Bonus for rallying (surviving longer) if scores are equal?
    # For now, simple score diff.
    return fitness

def crossover(parent1, parent2):
    """
    Creates a child by averaging weights of parents (or random selection).
    """
    child = BotNN(parent1.env)
    w1, b1 = parent1.nn.get_weights()
    w2, b2 = parent2.nn.get_weights()
    
    new_w = []
    new_b = []
    
    for i in range(len(w1)):
        # Randomly choose weights from p1 or p2
        mask_w = np.random.rand(*w1[i].shape) > 0.5
        nw = np.where(mask_w, w1[i], w2[i])
        new_w.append(nw)
        
        mask_b = np.random.rand(*b1[i].shape) > 0.5
        nb = np.where(mask_b, b1[i], b2[i])
        new_b.append(nb)
        
    child.nn.set_weights(new_w, new_b)
    return child

def mutate(bot):
    """
    Mutates the bot's weights.
    """
    weights, biases = bot.nn.get_weights()
    new_weights = []
    new_biases = []
    
    for w in weights:
        if np.random.rand() < MUTATION_RATE:
            noise = np.random.randn(*w.shape) * MUTATION_SCALE
            w += noise
        new_weights.append(w)
        
    for b in biases:
        if np.random.rand() < MUTATION_RATE:
            noise = np.random.randn(*b.shape) * MUTATION_SCALE
            b += noise
        new_biases.append(b)
        
    bot.nn.set_weights(new_weights, new_biases)

def save_bot(bot, filename):
    weights, biases = bot.nn.get_weights()
    with open(filename, 'wb') as f:
        pickle.dump({'weights': weights, 'biases': biases}, f)
    print(f"Saved model to {filename}")

def main():
    env = PongEnv(debugPrint=False)
    
    # Initialize population
    population = [BotNN(env) for _ in range(POPULATION_SIZE)]
    
    if not os.path.exists("models"):
        os.makedirs("models")
        
    for generation in range(GENERATIONS):
        print(f"--- Generation {generation} ---")
        fitness_scores = []
        
        for i, bot in enumerate(population):
            fitness = evaluate_bot(bot, env)
            fitness_scores.append(fitness)
            # print(f"Bot {i}: Fitness {fitness}")
            
        # Sort population by fitness (descending)
        sorted_indices = np.argsort(fitness_scores)[::-1]
        population = [population[i] for i in sorted_indices]
        fitness_scores = [fitness_scores[i] for i in sorted_indices]
        
        best_fitness = fitness_scores[0]
        avg_fitness = np.mean(fitness_scores)
        print(f"Best Fitness: {best_fitness}, Avg Fitness: {avg_fitness:.2f}")
        
        # Save best bot
        save_bot(population[0], f"models/best_gen_{generation}.pkl")
        save_bot(population[0], "models/best_model.pkl")
        
        # Selection and Reproduction
        new_population = []
        
        # Elitism: Keep best bots
        new_population.extend(population[:ELITISM_COUNT])
        
        # Fill the rest
        while len(new_population) < POPULATION_SIZE:
            # Tournament selection
            p1_idx = np.random.randint(0, POPULATION_SIZE // 2) # Pick from top half
            p2_idx = np.random.randint(0, POPULATION_SIZE // 2)
            
            parent1 = population[p1_idx]
            parent2 = population[p2_idx]
            
            child = crossover(parent1, parent2)
            mutate(child)
            new_population.append(child)
            
        population = new_population

if __name__ == "__main__":
    file_path = os.path.dirname(os.path.abspath(__file__))
    os.chdir(file_path)
    main()
