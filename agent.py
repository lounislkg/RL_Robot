import random
from state import State
 
class LinearAgent:
    def __init__(self, width=10, height=10, learning_rate=0.01):
        # Initialize weights with very small random values for stability
        self.weights = [0, 0]# [random.uniform(0.00, 0.02) for _ in range(2)]
        print("weights : ", self.weights)
        self.bias = 0.0
        self.learning_rate = learning_rate  # Reduced learning rate to prevent exploding gradients
        self.width = width
        self.height = height
    
    def act(self, state: State, epsilon=0.1):
        # Exploration: choose a random action with probability epsilon
        if random.random() < epsilon and epsilon != 0:
            return random.randint(0, 3)
            
        # U-learning: Calculate the utility of each action based on the current state and weights
        utilities = []
        for action in range(4):  # Assuming 4 possible actions: Up, Down, Left, Right
            # Calculate next state coordinates
            nx, ny = state.x, state.y
            if action == 0: ny += 1   # Up
            elif action == 1: ny -= 1 # Down
            elif action == 2: nx -= 1 # Left
            elif action == 3: nx += 1 # Right

            if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                nx, ny = state.x, state.y
            
            # Normalize coordinates (Feature Scaling)
            snx, sny = nx / self.width, ny / self.height
            utilities.append(self.weights[0] * snx + self.weights[1] * sny + self.bias)
            
        # Choose the action with the highest utility
        max_utility = max(utilities)
        best_actions = [i for i, u in enumerate(utilities) if u == max_utility]
        return random.choice(best_actions)

    def update(self, path: list[(State, int)], gamma=1.0):
        running_reward = 0
        for state, reward in reversed(path):
            running_reward = reward + (gamma * running_reward)

            # Normalize coordinates (Feature Scaling) to ensure stable updates
            nx, ny = state.x / self.width, state.y / self.height

            prediction = (self.weights[0] * nx) + (self.weights[1] * ny) + self.bias
            error = running_reward - prediction

            # Gradient update
            self.weights[0] += self.learning_rate * error * nx
            self.weights[1] += self.learning_rate * error * ny
            self.bias += self.learning_rate * error


class TabAgent:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.memory_table = [[0 for _ in range(width)] for _ in range(height)]  # Initialize memory table with zeros
        self.cumulative_reward = [[0 for _ in range(width)] for _ in range(height)]  # Initialize cumulative reward table
        self.num_visits = [[0 for _ in range(width)] for _ in range(height)]  # Initialize visit count table

    def act(self, state: State, epsilon=0.1):
        # Exploration: choose a random action with probability epsilon
        if random.random() < epsilon:
            return random.randint(0, 3)

        # Exploitation: choose the best action based on neighbor utilities
        # Action mapping in world.py: 0: Up (y+1), 1: Down (y-1), 2: Left (x-1), 3: Right (x+1)
        moves = [
            (state.x, state.y + 1, 0), # Up
            (state.x, state.y - 1, 1), # Down
            (state.x - 1, state.y, 2), # Left
            (state.x + 1, state.y, 3)  # Right
        ]
        
        max_val = -float('inf')
        best_actions = []
        
        for nx, ny, action in moves:
            # Check boundaries
            if 0 <= nx < self.width and 0 <= ny < self.height:
                val = self.memory_table[ny][nx]
                if val > max_val:
                    max_val = val
                    best_actions = [action]
                elif val == max_val:
                    best_actions.append(action)
        
        # If no valid moves or all have same value, choose randomly among best or all valid
        if not best_actions:
            return random.randint(0, 3)
            
        return random.choice(best_actions)
    
    def update_combined(self, path: list[(State, int)], gamma = 1.0, step_malus = 0):
        running_reward = 0
        for state, reward in reversed(path): 
            running_reward = reward + step_malus + gamma * running_reward  # Calculate the discounted reward
            self.num_visits[state.y][state.x] += 1  # Increment visit count for the state
            n = self.num_visits[state.y][state.x]
            self.cumulative_reward[state.y][state.x] += running_reward  # Update cumulative reward
            self.memory_table[state.y][state.x] = self.cumulative_reward[state.y][state.x] / n  # Update action value with average reward

        # print("Updated Memory Table:")
        # for row in reversed(self.memory_table):
        #     print(row)

    # def update_gradient(self, path: list[(State, int)]):
    #     for state, reward in reverse(path):
    #         print("Updating:", state)  # Debugging statement to check the state being updated
    #         self.cumulative_reward[state.x][state.y] += total_reward  # Update cumulative reward for the state  
    #         self.num_visits[state.x][state.y] += 1  # Increment visit count for the state
    #     for i in range(len(self.memory_table)):
    #         for j in range(len(self.memory_table[0])):
    #             if num_visits[i][j] > 0:  # Avoid division by zero
    #                 self.memory_table[i][j] = cumulative_reward[i][j] / num_visits[i][j]  # Update action value with average reward
    #
    #
    # def update(self, path: list[State], total_reward):
    #     for state in path:
    #         print("Updating:", state)  # Debugging statement to check the state being updated
    #         self.cumulative_reward[state.x][state.y] += total_reward  # Update cumulative reward for the state  
    #         self.num_visits[state.x][state.y] += 1  # Increment visit count for the state
    #     for i in range(len(self.memory_table)):
    #         for j in range(len(self.memory_table[0])):
    #             if num_visits[i][j] > 0:  # Avoid division by zero
    #                 self.memory_table[i][j] = cumulative_reward[i][j] / num_visits[i][j]  # Update action value with average reward
    #
