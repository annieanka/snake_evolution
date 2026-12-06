"""
Snake game engine used by evolution.py.

The board wraps around at the edges (moving off one side brings the snake in
on the other side). Directions: 0 = +x, 1 = +y, 2 = -x, 3 = -y.

Board cells are coded as:
    0 - empty
    1 - head
    2 - body
    3 - apple

Original author: Annie Karheiding.
Claude (Anthropic's AI assistant) altered this file to make it more formal
(comments, a loop instead of recursion, and small bug fixes listed in the
README). The game logic is Annie's own work.
"""

import random

EMPTY, HEAD, BODY, APPLE = 0, 1, 2, 3


class ManualPlayer:
    """Lets a human play in the terminal."""

    def move(self, board, current_dir):
        m = -1
        while m not in (0, 1, 2, 3):
            try:
                m = int(input("Which direction? (0 down, 1 right, 2 up, 3 left) "))
            except ValueError:
                pass
        return m


class Game:
    def __init__(self, player, board_size=(15, 17), random_seed=42, graph=False,
                 max_time=100, bonus_time=0):
        self.board_size = board_size
        self.player = player
        self.max_time = max_time
        self.bonus_time = bonus_time  # extra moves given for every apple eaten
        self.graph = graph

        self.board = []
        self.head_pos = (0, 0)
        self.apple_pos = (-1, -1)
        self.snake_parts = [(1, 0)]  # body, tail first

        self.moves = [2]
        self.points = 0
        self.time = 0
        self.alive = True

        self.rng = random.Random(random_seed)

    def game_over(self, win):
        if self.graph:
            print("Game over -", "you win!" if win else "you lose.")
            print("Points:", self.points)
        self.alive = False
        return self.points

    def move_apple(self):
        """Move the apple to a random empty square and give bonus time."""
        empty_squares = [(x, y)
                         for x in range(self.board_size[0])
                         for y in range(self.board_size[1])
                         if self.board[x][y] == EMPTY]
        if not empty_squares:
            self.game_over(True)
            return None

        x, y = self.rng.choice(empty_squares)
        self.apple_pos = (x, y)
        self.board[x][y] = APPLE
        self.max_time += self.bonus_time
        return (x, y)

    def initiate(self):
        self.board = [[EMPTY] * self.board_size[1] for _ in range(self.board_size[0])]
        x, y = self.head_pos
        self.board[x][y] = HEAD
        for (x, y) in self.snake_parts:
            self.board[x][y] = BODY
        self.move_apple()

    def move_snake(self, direction):
        x, y = self.head_pos
        self.board[x][y] = BODY
        self.snake_parts.append((x, y))

        dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][direction]
        x = (x + dx) % self.board_size[0]
        y = (y + dy) % self.board_size[1]
        self.head_pos = (x, y)

        # A list is a little slow here; a deque would help if it ever matters.
        x_tail, y_tail = self.snake_parts.pop(0)

        if self.board[x][y] == APPLE:
            # Eating: the tail stays, so the snake grows by one.
            self.snake_parts.insert(0, (x_tail, y_tail))
            self.points += 1
            self.board[x][y] = HEAD
            self.move_apple()
            return

        self.board[x_tail][y_tail] = EMPTY
        if self.board[x][y] == BODY:
            self.game_over(False)
        self.board[x][y] = HEAD

    def graphics(self):
        symbols = {EMPTY: ".", HEAD: "@", BODY: "o", APPLE: "*"}
        print()
        for row in self.board:
            print(" ".join(symbols[c] for c in row))

    def step(self):
        direction = self.player.move(self.board, self.moves[-1])

        # The snake can turn 90 degrees, but not reverse into itself.
        if direction == (self.moves[-1] + 2) % 4:
            direction = self.moves[-1]

        self.move_snake(direction)
        self.moves.append(direction)

        if self.graph:
            self.graphics()

        self.time += 1
        if self.alive and self.time >= self.max_time:
            self.game_over(False)

    def start(self):
        """Play a full game and return the number of apples eaten."""
        self.initiate()
        while self.alive:
            self.step()
        return self.points


if __name__ == "__main__":
    Game(ManualPlayer(), graph=True, max_time=1000).start()
