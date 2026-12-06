"""
Teaching a neural network to play Snake with a genetic algorithm.

No gradients are used. Each generation:
  1. every network plays a few games (the same random seeds for everyone),
  2. the best half survives unchanged,
  3. each survivor gets one child: a copy with small random noise added to
     all of its weights,
  4. the worst half is discarded.

The network sees the board centred on the snake's head (1 where there is
body, 0 elsewhere) and the apple's position relative to the head.

Usage:
    python evolution.py                         # train from scratch
    python evolution.py --generations 300 --save models
    python evolution.py --load models --watch   # watch the best snake play

Original author: Annie Karheiding.
Claude (Anthropic's AI assistant) altered this file to make it more formal
(command line options, file handling, comments and the bug fixes listed in
the README). The model, the training method and the experiments are Annie's
own work.
"""

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from snake import APPLE, BODY, HEAD, Game

BOARD_SIZE = (15, 17)


class SnakeNN(nn.Module):
    def __init__(self, input_size=2 + BOARD_SIZE[0] * BOARD_SIZE[1], hidden_size=64, output_size=4):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class SnakePlayer:
    def __init__(self, brain):
        self.brain = brain

    @staticmethod
    def process_board(board):
        """Turn the board into the network input.

        Returns a flat tensor: the board shifted so the head is at (0, 0),
        with 1.0 for body and 0.0 otherwise, followed by the apple's
        position relative to the head, scaled to [-0.5, 0.5).
        """
        b = np.array(board)
        size = np.array(b.shape)
        head = np.argwhere(b == HEAD)[0]
        apple = np.argwhere(b == APPLE)
        apple = apple[0] if len(apple) else head

        centred = np.roll(b, shift=tuple(-head), axis=(0, 1))
        body = (centred == BODY).astype(np.float32).ravel()
        apple_rel = ((apple - head) % size) / size - 0.5
        return torch.from_numpy(np.concatenate([body, apple_rel.astype(np.float32)]))

    @torch.no_grad()
    def move(self, board, current_dir):
        y = self.brain(self.process_board(board))
        new_dir = int(torch.argmax(y))
        # Never pick the move that reverses into the body: take the second best.
        if new_dir == (current_dir + 2) % 4:
            new_dir = int(torch.topk(y, k=2).indices[1])
        return new_dir


def evaluate(brain, seeds, max_time, bonus_time):
    points = 0
    for seed in seeds:
        g = Game(SnakePlayer(brain), board_size=BOARD_SIZE, random_seed=seed,
                 max_time=max_time, bonus_time=bonus_time)
        points += g.start()
    return points / len(seeds)


def next_generation(brains, mutation=0.01, max_time=32, bonus_time=32, games=2):
    """Score all brains, keep the best half, and add one mutated child each.

    Returns (new brains, scores of the old brains).
    """
    seeds = [random.randint(0, 10 ** 3) for _ in range(games)]  # same for all, new each gen
    scores = [evaluate(b, seeds, max_time, bonus_time) for b in brains]
    ranking = sorted(range(len(brains)), key=lambda i: scores[i], reverse=True)

    new_gen = []
    for i in ranking[: len(brains) // 2]:
        parent = brains[i]
        child = copy.deepcopy(parent)
        with torch.no_grad():
            for param in child.parameters():
                param += mutation * torch.randn_like(param)
        new_gen += [parent, child]
    return new_gen, scores


def load(n, folder):
    brains = []
    for i in range(n):
        b = SnakeNN()
        b.load_state_dict(torch.load(Path(folder) / f"{i}.pth", weights_only=True))
        brains.append(b)
    return brains


def save(brains, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(brains):
        torch.save(b.state_dict(), folder / f"{i}.pth")


def plot_progress(history, p=35, path="training_progress.png"):
    """Plot min, mean, max and a percentile band of the scores per generation."""
    import matplotlib.pyplot as plt

    data = np.array(history)
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(x, data.min(1), data.max(1), alpha=0.15, color="tab:blue", label="min to max")
    ax.fill_between(x, np.percentile(data, p, 1), np.percentile(data, 100 - p, 1),
                    alpha=0.4, color="tab:blue", label=f"{p}th to {100 - p}th percentile")
    ax.plot(x, data.mean(1), color="tab:red", linewidth=2, label="mean")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Apples eaten")
    ax.set_title("Training progress")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Evolve Snake-playing neural networks.")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--mutation", type=float, default=0.01, help="std of the weight noise")
    parser.add_argument("--games", type=int, default=2, help="games per snake per generation")
    parser.add_argument("--load", help="folder with saved models to continue from")
    parser.add_argument("--save", default="models", help="folder to save models in")
    parser.add_argument("--watch", action="store_true", help="only watch the best snake play")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    max_time = bonus_time = sum(BOARD_SIZE)  # enough moves to cross the board once per apple
    brains = load(args.population, args.load) if args.load else [SnakeNN() for _ in range(args.population)]

    if not args.watch:
        history = []
        for gen in range(args.generations):
            brains, scores = next_generation(brains, args.mutation, max_time, bonus_time, args.games)
            history.append(sorted(scores))
            print(f"Generation {gen:4d}  best {max(scores):5.2f}  "
                  f"mean {sum(scores) / len(scores):5.2f}  worst {min(scores):5.2f}")
            if gen % 10 == 9 or gen == args.generations - 1:
                save(brains, args.save)
        plot_progress(history)

    # brains[0] is the best snake of the last generation that was scored.
    Game(SnakePlayer(brains[0]), board_size=BOARD_SIZE, graph=True, random_seed=20,
         max_time=max_time, bonus_time=bonus_time).start()


if __name__ == "__main__":
    main()
