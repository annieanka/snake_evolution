# Snake AI with a genetic algorithm

A Snake game, and small neural networks that learn to play it **without backpropagation**. Instead they evolve: the best ones survive and get slightly changed copies.

## How it works

- `snake.py` is the game. The board is 15 × 17 and wraps around at the edges. You can play it yourself with `python snake.py`.
- `evolution.py` trains a population of networks (two hidden layers with 64 neurons, in PyTorch).
  - The network sees the board centred on the snake's head, plus where the apple is compared to the head. It answers with one of four directions.
  - Every generation, all snakes play the same games. The best half stays, each of them gets a child with a bit of random noise on the weights, and the worst half is removed.
  - The snakes only get a limited number of moves, and more moves for each apple. Otherwise the best strategy would just be to go around in circles forever.

## Run it

```bash
pip install torch numpy matplotlib
python evolution.py --generations 200          # trains, saves to models/ and plots the progress
python evolution.py --load models --watch      # watch the best snake play
python snake.py                                # play yourself
```

## Things I'd like to try next

- Crossover between two parents, not only mutation.
- A smaller view for the network (like just the squares around the head), which should make it learn faster.
- Comparing with reinforcement learning, for example DQN.

## Bugs fixed while cleaning up

- `random.seed = random_seed` overwrote the function instead of calling it, so the games were never actually seeded.
- Because of a leftover loop variable, the board part of the input was always zeros. So the snakes could only see the apple, never their own body (which explains a lot).
- The head and apple positions used the wrong board dimension.
- The game loop was recursive and needed a huge recursion limit. Now it's a normal loop.

Because of these fixes, my old saved models don't work anymore, so they aren't included.

## Credits

I wrote the game, the network and the training. Claude (Anthropic's AI assistant) altered the files to make them more formal: it added comments, command line options and this README, and fixed the bugs above.
