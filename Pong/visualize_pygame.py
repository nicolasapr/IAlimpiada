import pygame
import numpy as np
import os
from envpong import PongEnv
from bot import BotRightTracking, BotNN, BotRightHeuristic, BotRight

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

def main():
    # Initialize Pygame
    pygame.init()
    
    # Game Constants (matching envpong defaults)
    WIDTH = 400
    HEIGHT = 400
    FPS = 60
    
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Pong AI - Trained Model")
    clock = pygame.time.Clock()
    
    # Initialize Environment
    # We use debugPrint=False to avoid console spam
    env = PongEnv(width=WIDTH, height=HEIGHT, debugPrint=False)
    
    # Initialize Bots
    random_bot = BotRight(env)
    trained_bot = BotNN(env)
    
    # Load Model
    model_path = "models/best_model.pkl"
    if os.path.exists(model_path):
        trained_bot.load_model(model_path)
    else:
        print(f"Warning: {model_path} not found. Using random weights.")
        
    running = True
    
    # Reset environment
    obs, info = env.reset()
    trained_bot.observe(obs)
    random_bot.observe(obs)
    
    while running:
        # Event Handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        # Bot Actions
        action_p1 = trained_bot.act()
        action_p2 = random_bot.act()
        
        # Step Environment
        obs, reward, done, truncated, info = env.step(action_p1, action_p2)
        
        trained_bot.observe(obs)
        random_bot.observe(obs)
        
        # Render
        screen.fill(BLACK)
        
        # Get Game State
        state = env.game.states[-1]
        p1_pos = state.paddle1Position
        p2_pos = state.paddle2Position
        ball_pos = state.ballPosition
        
        paddle_w, paddle_h = env.game.paddleShape
        ball_w, ball_h = env.game.ballShape
        
        # Draw Paddle 1 (Left - Trained Bot)
        # Positions are centers, Pygame rects are top-left
        pygame.draw.rect(screen, WHITE, (p1_pos[0] - paddle_w/2, p1_pos[1] - paddle_h/2, paddle_w, paddle_h))
        
        # Draw Paddle 2 (Right - Random Bot)
        pygame.draw.rect(screen, WHITE, (p2_pos[0] - paddle_w/2, p2_pos[1] - paddle_h/2, paddle_w, paddle_h))
        
        # Draw Ball
        pygame.draw.rect(screen, WHITE, (ball_pos[0] - ball_w/2, ball_pos[1] - ball_h/2, ball_w, ball_h))
        
        # Draw Scores
        font = pygame.font.Font(None, 36)
        score_text = font.render(f"{state.player1Score} - {state.player2Score}", True, WHITE)
        screen.blit(score_text, (WIDTH//2 - score_text.get_width()//2, 10))
        
        pygame.display.flip()
        
        # Cap FPS
        clock.tick(FPS)
        
        if done or truncated:
            obs, info = env.reset()
            trained_bot.observe(obs)
            random_bot.observe(obs)
            
    pygame.quit()

if __name__ == "__main__":
    file_path = os.path.dirname(os.path.abspath(__file__))
    os.chdir(file_path)
    main()
