import random
import numpy as np

# Grid/game settings (match your game)
WIDTH, HEIGHT = 600, 400
CELL = 20

# Directions (grid steps)
LEFT = (-CELL, 0)
RIGHT = (CELL, 0)
UP = (0, -CELL)
DOWN = (0, CELL)

# Clockwise order for turning logic
DIRS = [RIGHT, DOWN, LEFT, UP]  # index 0 = RIGHT


class SnakeEnv:
    """
    Reinforcement Learning Environment:
      reset() -> state
      step(action) -> (next_state, reward, done, info)

    Actions:
      0 = turn left
      1 = go straight
      2 = turn right
    """

    def __init__(
        self,
        reward_eat=10.0,
        penalty_death=-100.0,
        reward_alive=0.1,
        reward_closer=0.2,
        penalty_farther=-0.2,
        max_steps_no_food=670
    ):
        # reward configuration
        self.reward_eat = reward_eat
        self.penalty_death = penalty_death
        self.reward_alive = reward_alive
        self.reward_closer = reward_closer
        self.penalty_farther = penalty_farther
        self.max_steps_no_food = max_steps_no_food

        self.reset()

    def reset(self):
        cx = (WIDTH // 2) // CELL * CELL
        cy = (HEIGHT // 2) // CELL * CELL
        self.snake = [(cx, cy), (cx - CELL, cy), (cx - 2 * CELL, cy)]
        self.dir_idx = 0  # RIGHT
        self.food = self._spawn_food()
        self.done = False

        self.score_apples = 0
        self.steps = 0
        self.steps_since_food = 0

        return self._get_state()

    def _spawn_food(self):
        # If snake fills the whole board, there is nowhere to spawn food.
        total_cells = (WIDTH // CELL) * (HEIGHT // CELL)
        if len(self.snake) >= total_cells:
            return None

        while True:
            x = random.randrange(0, WIDTH, CELL)
            y = random.randrange(0, HEIGHT, CELL)
            if (x, y) not in self.snake:
                return (x, y)

    def _out_of_bounds(self, p):
        return p[0] < 0 or p[0] >= WIDTH or p[1] < 0 or p[1] >= HEIGHT

    def _is_collision(self, p):
        # Static collision check against full body (used by rays)
        return self._out_of_bounds(p) or (p in self.snake)

    def _add(self, p, d):
        return (p[0] + d[0], p[1] + d[1])

    def _turn(self, action):
        # 0 left, 1 straight, 2 right
        if action == 0:
            self.dir_idx = (self.dir_idx - 1) % 4
        elif action == 2:
            self.dir_idx = (self.dir_idx + 1) % 4

    # --- bucket distances so the state space doesn't explode ---
    def _bucket(self, d):
        """
        Convert a distance (in grid steps) into a small category.
        Keeps Q-learning / DQN manageable.
        """
        if d <= 1:
            return 0  # very close
        if d <= 3:
            return 1  # close
        if d <= 6:
            return 2  # medium
        return 3      # far

    # --- ray distance until collision (wall or body) ---
    def _ray_to_collision(self, start, direction):
        """
        How many grid steps can we go in 'direction' before hitting wall/body?
        This encodes BOTH border and tail/body in one number (approximate).
        """
        steps = 0
        p = start
        while True:
            p = self._add(p, direction)
            steps += 1
            if self._is_collision(p):
                return steps

    def step(self, action):
        if self.done:
            return self._get_state(), 0.0, True, {}

        reward = 0.0
        reward += self.reward_alive  # longer life => more points

        head = self.snake[0]

        # If food is None, board is full already (win condition)
        if self.food is None:
            self.done = True
            reward += 500.0
            return self._get_state(), reward, True, {
                "apples": self.score_apples,
                "reason": "board_full"
            }

        old_dist = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])

        # turn + compute new head
        self._turn(action)
        direction = DIRS[self.dir_idx]
        new_head = self._add(head, direction)

        # Are we eating this step?
        will_eat = (self.food is not None and new_head == self.food)

        # Tail-safe collision: if not eating, tail moves, so it's safe to step onto tail.
        body = self.snake if will_eat else self.snake[:-1]

        if self._out_of_bounds(new_head) or (new_head in body):
            self.done = True
            reward += self.penalty_death
            return self._get_state(), reward, True, {"apples": self.score_apples}

        # Move
        self.snake.insert(0, new_head)
        self.steps += 1
        self.steps_since_food += 1

        # Eat
        if will_eat:
            reward += self.reward_eat
            self.score_apples += 1
            self.food = self._spawn_food()
            self.steps_since_food = 0

            # Win condition: no space left for new food
            if self.food is None:
                self.done = True
                reward += 500.0
                return self._get_state(), reward, True, {
                    "apples": self.score_apples,
                    "reason": "board_full"
                }
        else:
            self.snake.pop()

        # Optional shaping: closer/farther from food
        if self.food is not None:
            new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
            if new_dist < old_dist:
                reward += self.reward_closer
            else:
                reward += self.penalty_farther

        # Anti-stalling: if it doesn't eat for too long, end episode
        if self.steps_since_food > self.max_steps_no_food:
            self.done = True
            reward += -50.0
            return self._get_state(), reward, True, {
                "apples": self.score_apples,
                "reason": "stalled"
            }

        return self._get_state(), reward, False, {"apples": self.score_apples}

    def _danger_if_move_head_to(self, target_pos):
        """
        Helper used for 'danger' flags:
        Would moving the head to target_pos *this step* be deadly,
        considering tail-move logic?
        """
        if self._out_of_bounds(target_pos):
            return True

        # if moving onto food, tail does NOT move; otherwise tail moves
        will_eat = (self.food is not None and target_pos == self.food)
        body = self.snake if will_eat else self.snake[:-1]

        return target_pos in body

    def _get_state(self):
        """
        State features:
        - immediate danger straight/left/right (using correct tail-safe logic)
        - direction one-hot
        - food relative position
        - distance-to-wall buckets (left/right/up/down)
        - ray-to-collision buckets (straight/left/right)
        Returns: np.array(dtype=np.float32) of length 18
        """
        head = self.snake[0]
        hx, hy = head

        direction = DIRS[self.dir_idx]
        left_dir = DIRS[(self.dir_idx - 1) % 4]
        right_dir = DIRS[(self.dir_idx + 1) % 4]

        # immediate neighbor squares
        straight = self._add(head, direction)
        left = self._add(head, left_dir)
        right = self._add(head, right_dir)

        # use tail-safe danger logic
        danger_straight = int(self._danger_if_move_head_to(straight))
        danger_left = int(self._danger_if_move_head_to(left))
        danger_right = int(self._danger_if_move_head_to(right))

        moving_left = int(direction == LEFT)
        moving_right = int(direction == RIGHT)
        moving_up = int(direction == UP)
        moving_down = int(direction == DOWN)

        # food relative (if food=None, set all to 0)
        if self.food is None:
            food_left = food_right = food_up = food_down = 0
        else:
            food_left = int(self.food[0] < hx)
            food_right = int(self.food[0] > hx)
            food_up = int(self.food[1] < hy)
            food_down = int(self.food[1] > hy)

        # distance to walls in grid steps
        dist_left = hx // CELL
        dist_right = (WIDTH - CELL - hx) // CELL
        dist_up = hy // CELL
        dist_down = (HEIGHT - CELL - hy) // CELL

        dist_left_b = self._bucket(dist_left)
        dist_right_b = self._bucket(dist_right)
        dist_up_b = self._bucket(dist_up)
        dist_down_b = self._bucket(dist_down)

        # ray distances until collision (wall OR body) – approximate, uses static body
        ray_straight_b = self._bucket(self._ray_to_collision(head, direction))
        ray_left_b = self._bucket(self._ray_to_collision(head, left_dir))
        ray_right_b = self._bucket(self._ray_to_collision(head, right_dir))

        state = np.array([
            # immediate dangers
            danger_straight, danger_left, danger_right,
            # current movement direction
            moving_left, moving_right, moving_up,   moving_down,
            # food relative
            food_left, food_right, food_up, food_down,
            # wall distance buckets
            dist_left_b, dist_right_b, dist_up_b,   dist_down_b,
            # body/wall awareness via rays
            ray_straight_b, ray_left_b, ray_right_b
        ], dtype=np.float32)

        return state
