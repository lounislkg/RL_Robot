from numpy import average
from agent import LinearAgent
from agent import TabAgent
from stats_2 import ComparisonStats
import sys
import random
from world import GridWorld
from state import State

# --- DEFAULT PARAMETERS ---
DEFAULT_CONFIG = {
    "width": 4,
    "height": 3,
    "num_obstacles": 1,
    "terminal_x": 3,
    "terminal_y": 2,
    "num_episodes": 100,
    "gamma": 0.9,
    "epsilon": 0.1,
    "learning_rate": 0.01, # For Linear Agent
    "step_malus": -0.04,   # For Tabular Agent
    "max_steps": 4000,
    "agent_index": 1, # 1 for Tabular Agent, 2 for Linear Agent
    "pos_obstacles": None
}

def linear_agent(config):
    w, h = config["width"], config["height"]
    world = GridWorld(w, h, terminal_x=config["terminal_x"], terminal_y=config["terminal_y"], num_obstacles=config["num_obstacles"], pos_obstacles=config["pos_obstacles"])
    agent = LinearAgent(width=w, height=h, learning_rate=config["learning_rate"])
    lengths = []
    print(world)
    
    for i in range(config["num_episodes"]):
        finished = False
        path = []
        step_count = 0
        while not finished:
            state: State = world.state
            action = agent.act(state, epsilon=config["epsilon"])
            new_state, reward, done = world.step(action)
            path.append((state, reward))
            
            if done:
                finished = True
            step_count += 1
            if step_count > config["max_steps"]:
                print("Episode terminated due to step limit.")
                break
        
        agent.update(path, gamma=config["gamma"])
        lengths.append(len(path))
        world.reset()
    print("Training finished")
    return (lengths, agent)

def agent(config):
    w, h = config["width"], config["height"]
    world = GridWorld(w, h, terminal_x=config["terminal_x"], terminal_y=config["terminal_y"], num_obstacles=config["num_obstacles"], pos_obstacles=config["pos_obstacles"])
    lengths = []
    tab_agent = TabAgent(w, h)
    print(world)
    
    for i in range(config["num_episodes"]):
        finished = False
        path = []
        step_count = 0
        while not finished:
            state: State = world.state
            action = tab_agent.act(state, epsilon=config["epsilon"])
            new_state, reward, done = world.step(action)
            path.append((state, reward))
            
            if done:
                tab_agent.memory_table[new_state.y][new_state.x] = reward
                finished = True
            
            step_count += 1
            if step_count > config["max_steps"]:
                print("Episode terminated due to step limit.")
                break
        tab_agent.update_combined(path, gamma=config["gamma"], step_malus=config["step_malus"])
        lengths.append(len(path))
        world.reset()
    print("Training finished")
    return (lengths, tab_agent)


def manual(config):
    world = GridWorld(config["width"], config["height"], terminal_x=config["terminal_x"], terminal_y=config["terminal_y"], num_obstacles=config["num_obstacles"]) 
    print(world)  # Print the initial state of the grid world
    finished = False
    while(finished == False):
        action = int(input("Enter action (0: Up, 1: Down, 2: Left, 3: Right): "))
        new_state, reward, done = world.step(action)
        print(f"New state: {new_state}, Reward: {reward}, Done: {done}")
        if done:
            print("Target reached! Game over.")
            finished = True

def main():
    # You can change parameters here
    config = DEFAULT_CONFIG.copy()
    
    if len(sys.argv) > 1 and sys.argv[1] == "manual":
        manual(config)
    elif len(sys.argv) > 1 and sys.argv[1] == "tabular":
        agent(config)
    elif len(sys.argv) > 1 and sys.argv[1] == "linear":
        linear_agent(config)
    else:
        stats_comparison = ComparisonStats()
        # Scenario 1: Tab Agent + Linear Agent 
        print("Running agents in a 4x3 grid world...")
        w1, h1 = 4, 3
        tab_lenght, tab_agent = agent({**config, "width": w1, "height": h1, "num_obstacles": 1, "terminal_x": 3, "terminal_y": 2, "pos_obstacles": [[3, 0]]})
        lin_lenght, lin_agent = linear_agent({**config, "width": w1, "height": h1, "num_obstacles": 1, "terminal_x": 3, "terminal_y": 2, "pos_obstacles": [[3, 0]]})
        stats_comparison.set_data(1, tab_lenght, tab_agent, h1, w1)
        stats_comparison.set_data(2, lin_lenght, lin_agent, h1, w1)
        stats_comparison.plot_comparison()
        
        # Scenario 2: 10x10 grid world
        print("Running agents in a 10x10 grid world...")
        w2, h2 = 10, 10
        tab_lenght, tab_agent = agent({**config, "width": w2, "height": h2, "num_obstacles": 0, "terminal_x": 9, "terminal_y": 9})
        lin_lenght, lin_agent = linear_agent({**config, "width": w2, "height": h2, "num_obstacles": 0, "terminal_x": 9, "terminal_y": 9})
        stats_comparison.set_data(1, tab_lenght, tab_agent, h2, w2)
        stats_comparison.set_data(2, lin_lenght, lin_agent, h2, w2)
        stats_comparison.plot_comparison()

        # Runing a 10x10 grid world with 0 obstacles and a terminal state at (5, 5) for 100 episodes
        print("Running agents in a 10x10 grid world with no obstacles and a terminal state at (5, 5) for 100 episodes")
        w3, h3 = 10, 10
        tab_lenght, tab_agent = agent({**config, "width": 10, "height": 10, "num_obstacles": 0, "terminal_x": 5, "terminal_y": 5})
        lin_lenght, lin_agent = linear_agent({**config, "width": 10, "height": 10, "num_obstacles": 0, "terminal_x": 5, "terminal_y": 5})
        stats_comparison.set_data(1, tab_lenght, tab_agent, h3, w3)
        stats_comparison.set_data(2, lin_lenght, lin_agent, h3, w3)
        stats_comparison.plot_comparison()
if __name__ == "__main__":
    main()
