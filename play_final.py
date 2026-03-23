import sys
import pickle
import numpy as np
import pygame

from env_snake import SnakeEnv, WIDTH, HEIGHT, CELL

FPS = 15
DARK = (18, 18, 18)
GREEN = (60, 220, 120)
RED = (240, 80, 80)
WHITE = (240, 240, 240)
GRAY = (60, 60, 60)

def draw_grid(surface):
    for x in range(0, WIDTH, CELL):
        pygame.draw.line(surface, GRAY, (x, 0), (x, HEIGHT), 1)
    for y in range(0, HEIGHT, CELL):
        pygame.draw.line(surface, GRAY, (0, y), (WIDTH, y), 1)

def draw_text(surface, text, size, x, y):
    font = pygame.font.SysFont("consolas", size, bold=True)
    surface.blit(font.render(text, True, WHITE), (x, y))

def load_q(path="q_table.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def state_to_key(state):
    """Convert np.array state -> tuple so it matches Q-table keys."""
    # if state is already a tuple, this is safe anyway
    if isinstance(state, np.ndarray):
        return tuple(int(x) for x in state.tolist())
    return state

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake (Trained Q-learning)")
    clock = pygame.time.Clock()

    Q = load_q("q_table.pkl")
    env = SnakeEnv()

    state = env.reset()
    episode = 1

    while True:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    state = env.reset()
                    episode += 1
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # convert state to a hashable key for Q-table
        key = state_to_key(state)

        # GREEDY ONLY (no epsilon): always pick best action
        if key in Q:
            action = int(np.argmax(Q[key]))
        else:
            action = np.random.randint(0, 3)  # unseen state fallback

        state, reward, done, info = env.step(action)

        # Draw
        screen.fill(DARK)
        draw_grid(screen)

        # Food (handle board_full if food=None)
        if env.food is not None:
            fx, fy = env.food
            pygame.draw.rect(screen, RED, (fx, fy, CELL, CELL), border_radius=4)

        # Snake
        for i, (x, y) in enumerate(env.snake):
            color = GREEN if i != 0 else (120, 255, 180)
            pygame.draw.rect(screen, color, (x, y, CELL, CELL), border_radius=4)

        draw_text(screen, f"Episode: {episode}", 20, 10, 10)
        draw_text(screen, f"Apples: {env.score_apples}", 20, 10, 35)
        draw_text(screen, "R = new episode | ESC = quit", 18, 10, HEIGHT - 28)

        if done:
            draw_text(screen, "DONE (press R)", 30, WIDTH // 2 - 110, HEIGHT // 2 - 15)

        pygame.display.flip()

if __name__ == "__main__":
    main()
