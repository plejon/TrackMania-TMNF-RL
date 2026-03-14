import argparse
import sys

from trackmania_rl.agents.ppo_agent import PPOAgent
from trackmania_rl.env.tm_env import TrackManiaEnv
from trackmania_rl import config


def train():
    """Create environment and agent, train, then save the model."""
    env = TrackManiaEnv()
    agent = PPOAgent(env)
    agent.train(total_timesteps=100_000)
    agent.save()


def evaluate():
    """Create environment and agent, load checkpoint, and evaluate."""
    env = TrackManiaEnv()
    agent = PPOAgent(env)
    agent.load(config.CHECKPOINT_DIR)
    results = agent.evaluate()
    print(results)


def main(args=None):
    """CLI entry point with 'train' and 'eval' subcommands."""
    parser = argparse.ArgumentParser(description="TrackMania RL")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("train", help="Train the agent")
    subparsers.add_parser("eval", help="Evaluate the agent")

    parsed = parser.parse_args(args)

    if parsed.command == "train":
        train()
    elif parsed.command == "eval":
        evaluate()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
