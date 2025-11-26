from envpong import PongLogic
import random
import numpy as np
import pickle

# Random bot
class BotRight:
    def __init__(self, env):
        self.env = env
        
        # This bot doesn't require an initial observation
        self.obs = None
    
    def act(self):
        action = random.choice([PongLogic.PaddleMove.DOWN, PongLogic.PaddleMove.STILL, PongLogic.PaddleMove.UP])  
        return action
    
    def observe(self, obs):
        self.obs = obs

# Ball tracking bot (Right)
class BotRightTracking:
    def __init__(self, env):
        self.env = env
        
        # This bot requires an initial observation
        self.obs = [0]*len(env.observation_space.sample())
    
    def act(self):
        # ball tracking strategy
        p2y = self.obs[5]   # player 2 vertical position
        bally = self.obs[9] # ball vertical position
        
        if p2y < bally:
            action = PongLogic.PaddleMove.UP
        else:
            action = PongLogic.PaddleMove.DOWN
            
        return action
    
    def observe(self, obs):
        self.obs = obs
        
# Heuristic bot (Right) - Predicts ball position
class BotRightHeuristic:
    def __init__(self, env):
        self.env = env
        self.obs = [0]*len(env.observation_space.sample())
        self.target_y = 0.5 # Default to center
    
    def act(self):
        # Heuristic strategy: Predict where the ball will be when it reaches our x-coordinate
        
        p2x = self.obs[4]   # player 2 x position
        p2y = self.obs[5]   # player 2 y position
        
        ballx = self.obs[8]
        bally = self.obs[9]
        ballvx = self.obs[10]
        ballvy = self.obs[11]
        
        # If ball is moving towards us (positive vx for right player)
        if ballvx > 0:
            if abs(ballvx) < 1e-5:
                predicted_y = bally
            else:
                # Simple linear prediction
                slope = ballvy / ballvx
                
                # Target the surface of the paddle, not the center
                # Paddle width is 10, Ball width is 5. Window width 400.
                # Offset in normalized units: (5 + 2.5) / 400 = 7.5 / 400 = 0.01875
                offset = 0.01875
                target_x = p2x - offset
                
                dx = target_x - ballx
                dy = dx * slope
                predicted_y = bally + dy
                
                # Handle bounces (assuming [0, 1] range)
                while predicted_y < 0 or predicted_y > 1:
                    if predicted_y < 0:
                        predicted_y = -predicted_y
                    if predicted_y > 1:
                        predicted_y = 2 - predicted_y
                        
            self.target_y = predicted_y
        else:
            # Ball moving away, return to center
            self.target_y = 0.5
            
        # Move towards target
        if p2y < self.target_y - 0.02:
            return PongLogic.PaddleMove.UP
        elif p2y > self.target_y + 0.02:
            return PongLogic.PaddleMove.DOWN
        else:
            return PongLogic.PaddleMove.STILL
            
    def observe(self, obs):
        self.obs = obs

# Ball tracking bot
class BotLeft:
    def __init__(self, env):
        self.env = env
        
        # This bot requires an initial observation, set everything to zero
        self.obs = [0]*len(env.observation_space.sample())
    
    def act(self):
        # ball tracking strategy
        p1y = self.obs[1]   # player 1 vertical position
        bally = self.obs[9] # ball vertical position
        
        if p1y < bally:
            action = PongLogic.PaddleMove.UP
        else:
            action = PongLogic.PaddleMove.DOWN
            
        return action
    
    def observe(self, obs):
        self.obs = obs

# Neural Network Bot
class NeuralNetwork:
    def __init__(self, layer_sizes):
        self.layer_sizes = layer_sizes
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_sizes) - 1):
            # Initialize weights with random values
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1])
            b = np.random.randn(layer_sizes[i+1])
            self.weights.append(w)
            self.biases.append(b)
            
    def forward(self, x):
        a = x
        for i in range(len(self.weights)):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            # Tanh activation for all layers
            a = np.tanh(z)
        return a

    def get_weights(self):
        return self.weights, self.biases

    def set_weights(self, weights, biases):
        self.weights = weights
        self.biases = biases

class BotNN:
    def __init__(self, env):
        self.env = env
        self.obs = [0]*len(env.observation_space.sample())
        
        # 5 inputs: Paddle Y, Ball X, Ball Y, Ball VX, Ball VY
        # 1 output: Action value (-1 to 1)
        # Hidden layer: 10 neurons
        self.nn = NeuralNetwork([5, 10, 1])
        
    def act(self):
        if self.obs is None:
            return PongLogic.PaddleMove.STILL
            
        # Extract features (assuming Player 1 perspective for now)
        p1y = self.obs[1]
        ballx = self.obs[8]
        bally = self.obs[9]
        ballvx = self.obs[10]
        ballvy = self.obs[11]
        
        inputs = np.array([p1y, ballx, bally, ballvx, ballvy])
        
        output = self.nn.forward(inputs)
        val = output[0]
        
        if val > 0.33:
            return PongLogic.PaddleMove.UP
        elif val < -0.33:
            return PongLogic.PaddleMove.DOWN
        else:
            return PongLogic.PaddleMove.STILL
            
    def observe(self, obs):
        self.obs = obs

    def load_model(self, filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.nn.set_weights(data['weights'], data['biases'])
        print(f"Model loaded from {filename}")