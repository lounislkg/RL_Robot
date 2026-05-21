import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

class ComparisonStats:
    def __init__(self):
        self.agent1_name = "Tabular Agent"
        self.agent1_lengths = []
        self.agent1_heatmap = None
        
        self.agent2_name = "Linear Agent"
        self.agent2_lengths = []
        self.agent2_heatmap = None

    def set_data(self, agent_idx, lengths, agent_obj, height, width):
        if agent_idx == 1:
            self.agent1_lengths = lengths
            self.agent1_heatmap = self._generate_heatmap(agent_obj, height, width)
        else:
            self.agent2_lengths = lengths
            self.agent2_heatmap = self._generate_heatmap(agent_obj, height, width)

    def _generate_heatmap(self, agent, h, w):
        heatmap = [[0.0 for _ in range(w)] for _ in range(h)]
        
        if hasattr(agent, 'weights'):
            for y in range(h):
                for x in range(w):
                    snx, sny = x / w, y / h
                    utility = agent.weights[0] * snx + agent.weights[1] * sny + agent.bias
                    heatmap[y][x] = utility * 100 # On scale pour la visibilité comme dans l'ancien code
        
        elif hasattr(agent, 'memory_table'):
            for y in range(h):
                for x in range(w):
                    heatmap[y][x] = agent.memory_table[y][x]
                    
        return np.array(heatmap)

    def _calculate_moving_average(self, data, window=10):
        if not data: return []
        return [sum(data[max(0, i-window+1):i+1]) / (i - max(0, i-window+1) + 1) for i in range(len(data))]

    def plot_comparison(self):
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # Setup pour les deux agents (Index 0 = Tabulaire, Index 1 = Linéaire)
        configs = [
            (self.agent1_name, self.agent1_lengths, self.agent1_heatmap, 'blue', 'darkblue', 0),
            (self.agent2_name, self.agent2_lengths, self.agent2_heatmap, 'orange', 'darkorange', 1)
        ]

        for name, lengths, heatmap, c_raw, c_ma, col_idx in configs:
            ma = self._calculate_moving_average(lengths)
            axes[0, col_idx].plot(lengths, alpha=0.3, color=c_raw, label="Raw")
            axes[0, col_idx].plot(ma, color=c_ma, label="Moving Avg (10)")
            axes[0, col_idx].set_title(f"{name}: Episode Lengths")
            axes[0, col_idx].set_xlabel("Episode")
            axes[0, col_idx].set_ylabel("Steps")
            axes[0, col_idx].legend()
            axes[0, col_idx].grid(True, linestyle='--', alpha=0.6)

            if heatmap is not None:
                sns.heatmap(heatmap, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, col_idx])
                axes[1, col_idx].set_title(f"{name}: Utility Map")
                axes[1, col_idx].invert_yaxis()
            else:
                axes[1, col_idx].text(0.5, 0.5, "No Data", ha='center')

        plt.tight_layout()
        plt.show()
