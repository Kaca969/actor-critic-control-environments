# Actor-Critic Reinforcement Learning (PyTorch)

This repository contains my implementation of the Actor-Critic algorithm applied to two Gymnasium classic control environments:

- CartPole-v1
- Acrobot-v1

The project includes:

- Neural network policy (Actor)
- Neural network value function (Critic)
- Discounted return computation
- Advantage-based updates
- Gradient clipping for stability
- Training performance monitoring

## Repository Structure

cartpole/
train_actor_critic_cartpole.py

acrobot/
train_actor_critic_acrobot.py

## Installation

pip install -r requirements.txt

## Run

CartPole:
python cartpole/train_actor_critic_cartpole.py

Acrobot:
python acrobot/train_actor_critic_acrobot.py
