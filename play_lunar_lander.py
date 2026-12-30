import gymnasium as gym
import pygame

env = gym.make("LunarLander-v3", render_mode="human")

pygame.init()
screen = pygame.display.set_mode((600, 400))

obs, _ = env.reset()
done = False
action = 0

while not done:
    for event in pygame.event.get():
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_w:
                action = 2
            elif event.key == pygame.K_a:
                action = 3
            elif event.key == pygame.K_d:
                action = 1
            elif event.key == pygame.K_x:
                done = terminated or truncated
        if event.type == pygame.KEYUP:
            action = 0

    obs, reward, terminated, truncated, _ = env.step(action)

env.close()
pygame.quit()