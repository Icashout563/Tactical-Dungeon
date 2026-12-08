"""Model-free Q-Learning: the learner uses only reset, step and action choices."""
import random
from mdp import STATES, START, TERMINAL, actions


def train(environment, seed=1, strategy='decay', episodes=12000, gamma=.9, alpha=.15, log=False):
    rng = random.Random(seed)
    if strategy not in ('decay','optimistic'):
        raise ValueError('Unknown exploration strategy')
    initial = 25.0 if strategy == 'optimistic' else 0.0
    q = {s:{a:initial for a in actions(s)} for s in STATES}
    rewards = []
    events = []
    for episode in range(episodes):
        # Exploring starts give every abstract state a chance to be learned.
        state = environment.reset(rng.choice(STATES[:-1]))
        epsilon = max(.03, .7 * .998 ** episode) if strategy == 'decay' else .05
        total = 0
        for turn in range(40):
            choices = list(q[state])
            if rng.random() < epsilon:
                action = rng.choice(choices)
            else:
                action = max(choices,key=q[state].get)
            nxt,reward,done = environment.step(action)
            future = 0 if done else max(q[nxt].values())
            q[state][action] += alpha * (reward + gamma * future - q[state][action])
            total += reward * gamma ** turn
            if log and (episode < 10 or episode % 100 == 0):
                events.append({'episode':episode,'state':state,'action':action,'epsilon':epsilon,'reward':reward,'q':dict(q[state])})
            if done:
                break
            state = nxt
        rewards.append(total)
    policy = {s:max(q[s],key=q[s].get) for s in STATES if q[s]}
    return {'q':q,'policy':policy,'rewards':rewards,'events':events}
