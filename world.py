import random
from state import State

class GridWorld:
    def __init__(self, width: int, height: int, terminal_x=None, terminal_y=None, num_obstacles=0, pos_obstacles=None):
        """
        Initialize the GridWorld environment.
        :param width: Number of columns in the grid.
        :param height: Number of rows in the grid.
        :param terminal_x: X coordinate of the terminal state (optional).
        :param terminal_y: Y coordinate of the terminal state (optional).
        :param num_obstacles: Number of obstacles to place in the grid.
        :param pos_obstacles: List of (x, y) coordinates for predefined obstacles.
        """
        self.width = width
        self.height = height
        self.state = State(0, 0) # Agent always starts at (0, 0)
        self.terminals = []
        self.obstacles = []
        
        # Set terminal state (Reward = +1)
        if terminal_x is not None and terminal_y is not None:
            self.terminals.append([terminal_x, terminal_y])
        else: 
            # Pick a random terminal state, avoiding the start position
            while True:
                tx = random.randint(0, self.width - 1)
                ty = random.randint(0, self.height - 1)
                if [tx, ty] != [0, 0]:
                    self.terminals.append([tx, ty])
                    print(f"Randomly generated terminal state: [{tx}, {ty}]")
                    break

        # Handle obstacles placement
        if pos_obstacles is None:
            pos_obstacles = []

        for i in range(num_obstacles):
            # Use predefined position if available in the list
            if i < len(pos_obstacles):
                x, y = pos_obstacles[i]
                # Ensure the obstacle doesn't overlap with start, terminals, or existing obstacles
                if [x, y] != [0, 0] and [x, y] not in self.terminals and [x, y] not in self.obstacles:
                    self.obstacles.append([x, y])
            else:
                # Generate random obstacle position
                while True:
                    rx = random.randint(0, self.width - 1)
                    ry = random.randint(0, self.height - 1)
                    # Must not be the start, a terminal, or already an obstacle
                    if [rx, ry] != [0, 0] and [rx, ry] not in self.terminals and [rx, ry] not in self.obstacles:
                        self.obstacles.append([rx, ry])
                        print(f"Randomly generated obstacle: [{rx}, {ry}]")
                        break

    def reset(self):    
        self.state = State(0, 0)
        return self.state

    def step(self, action):
        x, y = self.state.x, self.state.y
        reward = 0
        if action == 0:  # Up
            y = min(y + 1, self.height - 1)
        elif action == 1:  # Down
            y = max(y - 1, 0)
        elif action == 2:  # Left
            x = max(x - 1, 0)
        elif action == 3:  # Right
            x = min(x + 1, self.width - 1)

        new_state = State(x, y)
        
        if [x, y] in self.obstacles:
            reward = -1
            done = True
        elif [x, y] in self.terminals:
            reward = 1
            done = True
        else:
            done = False
        
        self.state = new_state
        return new_state, reward, done
                
    def __str__(self):
        grid = ""
        print("Coords of T : ", self.terminals)
        print("Coords of X : ", self.obstacles)
        for j in range(self.height - 1, -1, -1):
            grid += str(j) + " : "
            for i in range(0, self.width, 1):
                if i == self.state.x and j == self.state.y:
                    grid += "A "
                elif [i, j] in self.terminals:
                    grid += "T "
                elif [i, j] in self.obstacles:
                    grid += "X "
                else:
                    grid += ". "
            grid += "\n"
        return grid
