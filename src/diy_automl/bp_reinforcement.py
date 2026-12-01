"""Tabular reinforcement learning in a deterministic CSV-defined environment."""

import csv
from math import isfinite
from random import Random

from .data_profile import read_header


COLUMNS = ("state", "action", "next_state", "reward")
METHODS = ("Q-learning", "SARSA")
INPUT_HINT = "強化学習には state, action, next_state, reward の4列を含む環境 CSV が必要です。"
HORIZON = 30
DISCOUNT = 0.95


def read_environment(source, *, encoding="utf-8-sig"):
    transitions = {}
    with source.open(encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header, _, error = read_header(reader)
        if error or not set(COLUMNS).issubset(header):
            raise ValueError(INPUT_HINT)
        if len(header) != len(set(header)):
            raise ValueError("環境 CSV の見出しに同名の列があります。")
        positions = [header.index(column) for column in COLUMNS]
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"環境 CSV の {reader.line_num} 行目で列数が合いません。")
            state, action, next_state, reward = (row[index].strip() for index in positions)
            try:
                value = float(reward)
            except ValueError:
                raise ValueError(f"環境 CSV の {reader.line_num} 行目の報酬を数値で指定してください。") from None
            if not (state and action and next_state and isfinite(value)):
                raise ValueError(f"環境 CSV の {reader.line_num} 行目の状態・行動・報酬を確認してください。")
            actions = transitions.setdefault(state, {})
            transition = (next_state, value)
            if actions.setdefault(action, transition) != transition:
                raise ValueError(f"同じ状態・行動に異なる遷移があります（{reader.line_num} 行目）。")
    if not transitions:
        raise ValueError("環境 CSV に遷移を1件以上指定してください。")
    return transitions


def evaluate_method(environment, method, *, episodes, learning_rate, epsilon, seed):
    """Fit a tabular policy and score it from each possible start state."""
    rng = Random(seed)
    states = sorted(environment)
    actions = {state: sorted(environment[state]) for state in states}
    values = {state: dict.fromkeys(actions[state], 0.0) for state in states}

    def greedy(state):
        return max(actions[state], key=values[state].__getitem__)

    def choose(state):
        return rng.choice(actions[state]) if rng.random() < epsilon else greedy(state)

    for _ in range(episodes):
        state = rng.choice(states)
        action = choose(state)
        for _ in range(HORIZON):
            next_state, reward = environment[state][action]
            terminal = next_state not in environment
            target = reward
            if not terminal:
                next_action = choose(next_state)
                bootstrap = next_action if method == "SARSA" else greedy(next_state)
                target += DISCOUNT * values[next_state][bootstrap]
            values[state][action] += learning_rate * (target - values[state][action])
            if terminal:
                break
            state, action = next_state, next_action

    policy = {state: greedy(state) for state in states}
    returns = []
    for state in states:
        total, weight = 0.0, 1.0
        for _ in range(HORIZON):
            state, reward = environment[state][policy[state]]
            total += weight * reward
            if state not in policy:
                break
            weight *= DISCOUNT
        returns.append(total)
    return sum(returns) / len(returns)
