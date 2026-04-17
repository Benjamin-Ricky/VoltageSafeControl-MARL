"""
Evolution Logger for LLM Strategy Optimizer

Records each generation's reward function code and performance metrics
for tracking the evolution process.
"""

import os
import json
import csv
from typing import Dict, List, Optional
from datetime import datetime
import numpy as np


class EvolutionLogger:
    """
    Logger for tracking reward function evolution across generations.
    """
    
    def __init__(self, log_dir: str = "./evolution_logs/"):
        """
        Initialize evolution logger.
        
        Args:
            log_dir: Directory to save evolution logs
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # Create log files
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_file = os.path.join(log_dir, f"evolution_{timestamp}.csv")
        self.json_file = os.path.join(log_dir, f"evolution_{timestamp}.json")
        self.code_dir = os.path.join(log_dir, "reward_functions")
        os.makedirs(self.code_dir, exist_ok=True)
        
        # Initialize CSV file
        self._init_csv()
        
        # Storage for all generations
        self.generations = []
    
    def _init_csv(self):
        """Initialize CSV file with headers"""
        with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Generation',
                'Timestamp',
                'Avg_Voltage_Violation',
                'Power_Loss',
                'Agent_Convergence_Speed',
                'Voltage_Variance',
                'Violation_Count',
                'Avg_Violation_Percentage',
                'Reward_Code_File',
                'Fitness_Score'
            ])
    
    def log_generation(
        self,
        generation: int,
        reward_code: str,
        performance_data: Dict,
        fitness_score: Optional[float] = None
    ):
        """
        Log a generation's data.
        
        Args:
            generation: Generation number (0-indexed)
            reward_code: Reward function code
            performance_data: Dictionary with performance metrics:
                - avg_voltage_violation
                - power_loss
                - agent_convergence_speed
                - voltage_variance
                - violation_count
                - avg_violation_percentage
            fitness_score: Optional fitness score for this generation
        """
        timestamp = datetime.now().isoformat()
        
        # Save reward code to file
        code_file = os.path.join(self.code_dir, f"generation_{generation:03d}.py")
        with open(code_file, 'w', encoding='utf-8') as f:
            f.write(f"# Generation {generation}\n")
            f.write(f"# Timestamp: {timestamp}\n")
            f.write(f"# Performance: {json.dumps(performance_data, indent=2)}\n\n")
            f.write(reward_code)
        
        # Calculate fitness score if not provided
        if fitness_score is None:
            fitness_score = self._calculate_fitness(performance_data)
        
        # Prepare data for CSV
        csv_row = [
            generation,
            timestamp,
            performance_data.get('avg_voltage_violation', 'N/A'),
            performance_data.get('power_loss', 'N/A'),
            performance_data.get('agent_convergence_speed', 'N/A'),
            performance_data.get('voltage_variance', 'N/A'),
            performance_data.get('violation_count', 'N/A'),
            performance_data.get('avg_violation_percentage', 'N/A'),
            code_file,
            fitness_score
        ]
        
        # Write to CSV
        with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(csv_row)
        
        # Store in memory
        generation_data = {
            'generation': generation,
            'timestamp': timestamp,
            'reward_code': reward_code,
            'reward_code_file': code_file,
            'performance_data': performance_data,
            'fitness_score': fitness_score
        }
        self.generations.append(generation_data)
        
        # Save to JSON (append to file)
        self._save_json()
        
        print(f"\n[Evolution Logger] Generation {generation} logged:")
        print(f"  Code file: {code_file}")
        print(f"  Fitness score: {fitness_score:.4f}")
    
    def _calculate_fitness(self, performance_data: Dict) -> float:
        """
        Calculate fitness score for a generation.
        Lower is better (we want to minimize violations and losses).
        
        Args:
            performance_data: Performance metrics
            
        Returns:
            Fitness score
        """
        # Normalize metrics (assuming typical ranges)
        avg_violation = performance_data.get('avg_voltage_violation', 1.0)
        if isinstance(avg_violation, str):
            avg_violation = 1.0
        
        power_loss = performance_data.get('power_loss', 0.0)
        if isinstance(power_loss, str):
            power_loss = 0.0
        
        voltage_variance = performance_data.get('voltage_variance', 1.0)
        if isinstance(voltage_variance, str):
            voltage_variance = 1.0
        if voltage_variance is None:
            voltage_variance = 1.0  # Default value if None
        
        # Fitness = weighted sum of normalized metrics
        # Lower is better
        fitness = (
            avg_violation * 10.0 +      # Weight violations heavily
            power_loss * 0.1 +          # Weight power loss
            voltage_variance * 5.0      # Weight voltage variance
        )
        
        return float(fitness)
    
    def _save_json(self):
        """Save all generations to JSON file"""
        with open(self.json_file, 'w', encoding='utf-8') as f:
            json.dump(self.generations, f, indent=2, ensure_ascii=False)
    
    def get_best_generation(self) -> Optional[Dict]:
        """
        Get the generation with the best (lowest) fitness score.
        
        Returns:
            Generation data dictionary or None
        """
        if not self.generations:
            return None
        
        best = min(self.generations, key=lambda x: x.get('fitness_score', float('inf')))
        return best
    
    def get_evolution_summary(self) -> Dict:
        """
        Get summary of evolution process.
        
        Returns:
            Summary dictionary
        """
        if not self.generations:
            return {}
        
        fitness_scores = [g.get('fitness_score', float('inf')) for g in self.generations]
        
        return {
            'total_generations': len(self.generations),
            'best_fitness': min(fitness_scores) if fitness_scores else None,
            'worst_fitness': max(fitness_scores) if fitness_scores else None,
            'avg_fitness': np.mean(fitness_scores) if fitness_scores else None,
            'fitness_improvement': fitness_scores[0] - fitness_scores[-1] if len(fitness_scores) > 1 else None,
            'best_generation': self.get_best_generation()
        }
    
    def print_evolution_summary(self):
        """Print evolution summary to console"""
        summary = self.get_evolution_summary()
        
        print("\n" + "=" * 80)
        print("Evolution Summary")
        print("=" * 80)
        print(f"Total generations: {summary.get('total_generations', 0)}")
        print(f"Best fitness: {summary.get('best_fitness', 'N/A')}")
        print(f"Worst fitness: {summary.get('worst_fitness', 'N/A')}")
        print(f"Average fitness: {summary.get('avg_fitness', 'N/A')}")
        if summary.get('fitness_improvement') is not None:
            improvement = summary['fitness_improvement']
            print(f"Fitness improvement: {improvement:.4f} ({'↑' if improvement > 0 else '↓'})")
        
        best_gen = summary.get('best_generation')
        if best_gen:
            print(f"\nBest generation: {best_gen['generation']}")
            print(f"  Fitness: {best_gen.get('fitness_score', 'N/A')}")
            print(f"  Code file: {best_gen.get('reward_code_file', 'N/A')}")

