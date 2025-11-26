import numpy as np
import pickle
import sklearn

# QWOP Bot with State Machine Walker
class Bot:
    def __init__(self, env):
        self.env = env
        self.obs = None
        
        # State machine for walking
        # States:
        # 0: Initial pose (optional)
        # 1: Left Thigh Forward, Right Thigh Back (Split)
        # 2: Left Calf Down (Push)
        # 3: Right Thigh Forward, Left Thigh Back (Split)
        # 4: Right Calf Down (Push)
        
        self.state = 0
        self.timer = 0
        
        # Action values: [thighL, thighR, calfL, calfR]
        # Range [-1, 1]
        
    def act(self):
        # Default action: relax
        action = [0, 0, 0, 0]
        
        if self.obs is None:
            return action
            
        # Extract observations
        # 0: char_x, 1: char_y, 2: head_x, 3: head_y, 4: torso_x, 5: torso_y
        # 6: footL_x, 7: footL_y, 8: footR_x, 9: footR_y
        
        torso_x = self.obs[4]
        footL_x = self.obs[6]
        footR_x = self.obs[8]
        
        # Simple State Machine based on foot position
        # Goal: Keep one foot ahead of the other in a cycle
        
        # Calculate relative foot positions
        # If Left foot is significantly behind Right foot, we want to bring it forward (Phase 1)
        # If Right foot is significantly behind Left foot, we want to bring it forward (Phase 2)
        
        # Hysteresis threshold to prevent rapid switching
        threshold = 0.5 # Adjust based on scale. 
        # Note: In envqwop, positions are raw. Let's check the values during runtime or assume standard physics units.
        # The previous code had a timer, suggesting open loop was unstable.
        
        # Strategy: Q+P (Left Thigh Fwd, Right Calf Push) vs W+O (Right Thigh Fwd, Left Calf Push)
        
        # Phase 0: Initial kick (if needed, or just start with Phase 1)
        
        if self.state == 0:
            # Start Phase: Try to move Left Leg Forward (Q+P)
            # Q: ThighL +1, ThighR -1
            # P: CalfL -1, CalfR +1
            action = [1, -1, -1, 1]
            
            # Transition: When Left Foot is clearly ahead of Right Foot
            if footL_x > footR_x + threshold:
                self.state = 1
                
        elif self.state == 1:
            # Phase 2: Move Right Leg Forward (W+O)
            # W: ThighL -1, ThighR +1
            # O: CalfL +1, CalfR -1
            action = [-1, 1, 1, -1]
            
            # Transition: When Right Foot is clearly ahead of Left Foot
            if footR_x > footL_x + threshold:
                self.state = 0
                
        # Stability check (optional): If torso is too low, maybe panic or try to recover?
        # For now, keep it simple.
        
        return action
    
    def observe(self, obs):
        self.obs = obs

class BotNN:
    def __init__(self, env, model_path="models/qwop_qlearning_final.pkl"):
        self.env = env
        self.obs = None
        self.model = None
        
        # Action Space Discretization (Must match training)
        self.actions = [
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
        
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"Loaded model from {model_path}")
        except FileNotFoundError:
            print(f"Model not found at {model_path}. Bot will do nothing.")
            
    def act(self):
        if self.obs is None or self.model is None:
            return [0, 0, 0, 0]
            
        state = np.array(self.obs).reshape(1, -1)
        
        # Predict Q-values
        q_values = self.model.predict(state)
        
        # Select best action
        action_idx = np.argmax(q_values[0])
        
        return self.actions[action_idx]
        
    def observe(self, obs):
        self.obs = obs