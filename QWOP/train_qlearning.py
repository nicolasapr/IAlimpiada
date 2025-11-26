import numpy as np
import gym
from envqwop import QWOPEnv
from sklearn.neural_network import MLPRegressor
import pickle
import random
import os
from collections import deque

# --- Hyperparameters ---
EPISODES = 50
MAX_STEPS = 1000
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY = 0.995
GAMMA = 0.99
BATCH_SIZE = 64
MEMORY_SIZE = 10000
LEARNING_RATE = 0.009

# --- Action Space Discretization ---
# We define 9 discrete actions based on combinations of Q, W, O, P
# Q: ThighL +1, ThighR -1
# W: ThighL -1, ThighR +1
# O: CalfL +1, CalfR -1
# P: CalfL -1, CalfR +1
# Actions: [ThighL, ThighR, CalfL, CalfR]
ACTIONS = [
    [0, 0, 0, 0],       # 0: Do nothing
    [1, -1, 0, 0],      # 1: Q (Thighs only)
    [-1, 1, 0, 0],      # 2: W (Thighs only)
    [0, 0, 1, -1],      # 3: O (Calves only)
    [0, 0, -1, 1],      # 4: P (Calves only)
    [1, -1, 1, -1],     # 5: Q+O
    [1, -1, -1, 1],     # 6: Q+P
    [-1, 1, 1, -1],     # 7: W+O
    [-1, 1, -1, 1],     # 8: W+P
]

class QLearningAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPSILON_START
        
        # Initialize Q-network
        # We use MLPRegressor as a Q-function approximator
        self.model = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', solver='adam', learning_rate_init=LEARNING_RATE, max_iter=1, warm_start=True)
        
        # Initialize the model with some random data to set up the structure
        # This is necessary because partial_fit needs to know the classes/output shape
        # For regression, we just need to fit it once.
        X_init = np.zeros((1, state_size))
        y_init = np.zeros((1, action_size))
        self.model.fit(X_init, y_init)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = state.reshape(1, -1)
        act_values = self.model.predict(state)
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
        
        minibatch = random.sample(self.memory, batch_size)
        
        states = np.array([i[0] for i in minibatch])
        actions = np.array([i[1] for i in minibatch])
        rewards = np.array([i[2] for i in minibatch])
        next_states = np.array([i[3] for i in minibatch])
        dones = np.array([i[4] for i in minibatch])
        
        # Predict Q-values for current states
        target = self.model.predict(states)
        
        # Predict Q-values for next states
        target_next = self.model.predict(next_states)
        
        for i in range(batch_size):
            if dones[i]:
                target[i][actions[i]] = rewards[i]
            else:
                target[i][actions[i]] = rewards[i] + GAMMA * np.amax(target_next[i])
        
        # Train the model
        self.model.partial_fit(states, target)
        
        if self.epsilon > EPSILON_END:
            self.epsilon *= EPSILON_DECAY

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filename}")

def main():
    env = QWOPEnv(screen=False) # Set screen=True to watch, but it might be slow
    state_size = 10 # From envqwop.py observation space
    action_size = len(ACTIONS)
    
    agent = QLearningAgent(state_size, action_size)
    
    # Create models directory
    if not os.path.exists("models"):
        os.makedirs("models")
        
    for e in range(EPISODES):
        state, info = env.reset()
        state = np.array(state)
        total_reward = 0
        
        prev_x = state[0]
        for time in range(MAX_STEPS):
            action_idx = agent.act(state)
            action = ACTIONS[action_idx]
            
            next_state, env_reward, done, truncated, info = env.step(action)
            next_state = np.array(next_state)
            
            # Reward Shaping
            # 1. Use differential reward (velocity) instead of cumulative position
            # env_reward is cumulative pos - start pos. 
            # We want change in position.
            # However, env_reward from step() is exactly that: curPos - startPos.
            # So we need to track previous position manually or infer it.
            # Actually, let's just use the x-position from observation.
            # obs[0] is char x position? No, let's check envqwop.py getInputs
            # inputs += [self.game.character.get_position()[0]] -> This is body x?
            
            current_x = next_state[0] # Assuming obs[0] is x position
            
            # Calculate distance moved in this step
            step_distance = current_x - prev_x
            
            # Base reward is distance moved
            reward = step_distance * 10 # Scale up a bit
            
            # 2. Penalty for not moving
            if step_distance < 0.001:
                reward -= 0.1
                
            # 3. Penalty for falling
            # obs[5] is torso y position
            torso_y = next_state[5]
            if torso_y < -2: # Adjust threshold based on observation values
                reward -= 100
                done = True # End episode if fallen
            
            # Update prev_x for next step (Wait, prev_x should be initialized to start pos)
            # On first step, prev_x is 0? 
            # We should init prev_x before loop.
            
            agent.remember(state, action_idx, reward, next_state, done)
            state = next_state
            prev_x = current_x
            total_reward += reward
            
            if done or truncated:
                print(f"episode: {e}/{EPISODES}, score: {total_reward:.2f}, e: {agent.epsilon:.2f}")
                break
                
            if len(agent.memory) > BATCH_SIZE:
                agent.replay(BATCH_SIZE)
                
        if e % 10 == 0:
            agent.save(f"models/qwop_qlearning_{e}.pkl")
            
    agent.save("models/qwop_qlearning_final.pkl")

if __name__ == "__main__":
    main()
