import random
import time
import pickle
import numpy as np
from collections import defaultdict
from env_snake import SnakeEnv

SAVE_PATH = "q_table.pkl"

def load_q(path=SAVE_PATH):
    Q = defaultdict(lambda: np.zeros(3, dtype=np.float32))
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        for k, v in data.items():
            Q[k] = np.array(v, dtype=np.float32)
        print(f"Loaded existing Q-table: {path} (states={len(Q):,})")
    except FileNotFoundError:
        print("No existing Q-table found. Starting from scratch.")
    return Q

def save_q(Q, path=SAVE_PATH):
    with open(path, "wb") as f:
        pickle.dump(dict(Q), f)

def eval_greedy(env, Q, games=20):
    """Play with NO randomness (always take best action) to measure real skill."""
    scores = []
    for _ in range(games):
        state = env.reset()
        state_key = tuple(state)

        while True:
            action = int(np.argmax(Q[state_key])) if state_key in Q else 1
            next_state, reward, done, info = env.step(action)
            state = next_state
            state_key = tuple(state)

            if done:
                scores.append(info.get("apples", 0))
                break

    return float(np.mean(scores)), int(np.max(scores))

def train_forever(
    alpha=0.1,
    gamma=0.9,
    eps_start=0.02,
    eps_end=0.005,
    eps_decay=0.999999,
    print_every=100,
    save_every=50_000,
    eval_every=100_000
):
    env = SnakeEnv()
    Q = load_q(SAVE_PATH)

    epsilon = eps_start
    best_apples = 0
    episode = 0

    start_time = time.time()

    try:
        while True:
            episode += 1

            state = env.reset()
            state_key = tuple(state)

            apples_this_ep = 0
            total_reward = 0.0

            while True:
                if random.random() < epsilon:
                    action = random.randint(0, 2)
                else:
                    action = int(np.argmax(Q[state_key])) if state_key in Q else 1

                next_state, reward, done, info = env.step(action)
                next_state_key = tuple(next_state)

                total_reward += reward

                Qs = Q[state_key]
                Qs[action] = Qs[action] + alpha * (
                    reward + gamma * np.max(Q[next_state_key]) - Qs[action]
                )

                state = next_state
                state_key = next_state_key

                if done:
                    apples_this_ep = info.get("apples", 0)
                    best_apples = max(best_apples, apples_this_ep)
                    break

            epsilon = max(eps_end, epsilon * eps_decay)

            if episode % print_every == 0:
                minutes = (time.time() - start_time) / 60.0
                print(
                    f"Ep {episode:,} | last_apples={apples_this_ep} | best={best_apples} "
                    f"| eps={epsilon:.4f} | states={len(Q):,} | mins={minutes:.1f}"
                )

            if episode % save_every == 0:
                save_q(Q, SAVE_PATH)
                print(f"Saved checkpoint: {SAVE_PATH} (states={len(Q):,})")

            if eval_every and episode % eval_every == 0:
                avg_score, max_score = eval_greedy(env, Q, games=20)
                print(f"GREEDY EVAL (20 games): avg={avg_score:.1f}, max={max_score}")

    except KeyboardInterrupt:
        print("\nStopping... saving Q-table.")
        save_q(Q, SAVE_PATH)
        print("Saved:", SAVE_PATH)

if __name__ == "__main__":
    train_forever()