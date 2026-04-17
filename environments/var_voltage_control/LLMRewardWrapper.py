"""
LLM Reward Wrapper for Voltage Control Environment

This wrapper allows injecting a custom LLM-based reward function while preserving
the original Primal-Dual constraint logic from the VoltageControl environment.

Key Features:
- Preserves original voltage barrier function (Primal constraint)
- Allows external LLM reward function injection
- Combines both reward components with configurable weights
- Provides clear interface for dynamic reward function replacement
"""

import numpy as np
from typing import Callable, Optional, Dict, Any
from ..multiagentenv import MultiAgentEnv


class LLMRewardWrapper(MultiAgentEnv):
    """
    Wrapper for VoltageControl environment that combines original Primal-Dual
    reward logic with LLM-based reward function.
    
    The original reward structure:
        reward = - (voltage_barrier_loss * voltage_weight + q_loss * q_weight)
    
    With LLM integration:
        reward = - (voltage_barrier_loss * voltage_weight + q_loss * q_weight) 
                 + llm_reward_weight * calculate_llm_reward(obs, action, info)
    
    Voltage Constraints:
        - Lower bound: 0.95 p.u. (default, configurable via v_lower)
        - Upper bound: 1.05 p.u. (default, configurable via v_upper)
    """
    
    def __init__(
        self,
        env: MultiAgentEnv,
        calculate_llm_reward: Optional[Callable] = None,
        llm_reward_weight: float = 1.0,
        llm_reward_mode: str = "additive",
        preserve_original: bool = True
    ):
        """
        Initialize LLM Reward Wrapper.
        
        Args:
            env: The wrapped VoltageControl environment instance
            calculate_llm_reward: External function to calculate LLM reward.
                                 Signature: (obs, action, info) -> float or np.ndarray
                                 - obs: Current observations (list of agent observations)
                                 - action: Actions taken (numpy array)
                                 - info: Info dict from environment step
            llm_reward_weight: Weight for LLM reward component (default: 1.0)
            llm_reward_mode: How to combine rewards
                            - "additive": original_reward + llm_reward_weight * llm_reward
                            - "multiplicative": original_reward * (1 + llm_reward_weight * llm_reward)
                            - "replace": Replace original reward entirely (preserve_original=False)
            preserve_original: Whether to preserve original Primal-Dual reward logic
                              (default: True, if False, only LLM reward is used)
        """
        self.env = env
        self._calculate_llm_reward = calculate_llm_reward
        self.llm_reward_weight = llm_reward_weight
        self.llm_reward_mode = llm_reward_mode
        self.preserve_original = preserve_original
        
        # Store original reward components for analysis
        self.last_original_reward = None
        self.last_llm_reward = None
        self.last_combined_reward = None
        
        # Validate reward mode
        assert llm_reward_mode in ["additive", "multiplicative", "replace"], \
            f"Invalid llm_reward_mode: {llm_reward_mode}. Must be 'additive', 'multiplicative', or 'replace'"
        
        # Expose environment attributes
        self.n_agents = env.n_agents
        self.episode_limit = env.episode_limit
        
        # Extract voltage constraints from environment
        if hasattr(env, 'v_lower') and hasattr(env, 'v_upper'):
            self.v_lower = env.v_lower  # Default: 0.95 p.u.
            self.v_upper = env.v_upper  # Default: 1.05 p.u.
        else:
            self.v_lower = 0.95
            self.v_upper = 1.05
        
        # Extract reward weights from environment
        if hasattr(env, 'voltage_weight'):
            self.voltage_weight = env.voltage_weight
        else:
            self.voltage_weight = 1.0
            
        if hasattr(env, 'q_weight'):
            self.q_weight = env.q_weight
        else:
            self.q_weight = 0.1
    
    def set_llm_reward_function(self, calculate_llm_reward: Callable):
        """
        Dynamically set or replace the LLM reward function.
        
        This method allows runtime replacement of the reward function,
        useful for iterative refinement or A/B testing.
        
        Args:
            calculate_llm_reward: Function with signature (obs, action, info) -> float or np.ndarray
        """
        self._calculate_llm_reward = calculate_llm_reward
        print(f"LLM reward function updated at runtime.")
    
    def set_llm_reward_weight(self, weight: float):
        """
        Dynamically adjust the weight of LLM reward component.
        
        Args:
            weight: New weight value
        """
        self.llm_reward_weight = weight
        print(f"LLM reward weight updated to {weight}.")
    
    def set_llm_reward_mode(self, mode: str):
        """
        Dynamically change the reward combination mode.
        
        Args:
            mode: One of "additive", "multiplicative", "replace"
        """
        assert mode in ["additive", "multiplicative", "replace"], \
            f"Invalid mode: {mode}"
        self.llm_reward_mode = mode
        print(f"LLM reward mode updated to {mode}.")
    
    def get_voltage_constraints(self) -> Dict[str, float]:
        """
        Get current voltage constraint bounds.
        
        Returns:
            Dictionary with 'v_lower' and 'v_upper' keys
        """
        return {
            'v_lower': self.v_lower,
            'v_upper': self.v_upper,
            'voltage_range': self.v_upper - self.v_lower
        }
    
    def get_reward_components(self) -> Dict[str, Any]:
        """
        Get the last computed reward components for analysis.
        
        Returns:
            Dictionary containing:
            - 'original_reward': Original Primal-Dual reward
            - 'llm_reward': LLM reward component
            - 'combined_reward': Final combined reward
            - 'voltage_constraint_violations': Number of buses outside [v_lower, v_upper]
        """
        return {
            'original_reward': self.last_original_reward,
            'llm_reward': self.last_llm_reward,
            'combined_reward': self.last_combined_reward,
            'voltage_constraints': self.get_voltage_constraints()
        }
    
    def _compute_llm_reward(self, obs, action, info: Dict) -> float:
        """
        Compute LLM reward component.
        
        Args:
            obs: Current observations
            action: Actions taken
            info: Info dictionary from environment
            
        Returns:
            LLM reward value (0.0 if no LLM function is set)
        """
        if self._calculate_llm_reward is None:
            return 0.0
        
        try:
            llm_reward = self._calculate_llm_reward(obs, action, info)
            
            # Handle different return types
            if isinstance(llm_reward, np.ndarray):
                # If array, take mean for scalar reward
                llm_reward = float(np.mean(llm_reward))
            elif isinstance(llm_reward, (list, tuple)):
                llm_reward = float(np.mean(llm_reward))
            else:
                llm_reward = float(llm_reward)
                
            return llm_reward
        except Exception as e:
            print(f"Warning: LLM reward calculation failed: {e}. Using 0.0.")
            return 0.0
    
    def _combine_rewards(self, original_reward: float, llm_reward: float) -> float:
        """
        Combine original and LLM rewards according to the specified mode.
        
        Args:
            original_reward: Original Primal-Dual reward
            llm_reward: LLM reward component
            
        Returns:
            Combined reward value
        """
        if not self.preserve_original:
            # Replace mode: only use LLM reward
            return self.llm_reward_weight * llm_reward
        
        if self.llm_reward_mode == "additive":
            return original_reward + self.llm_reward_weight * llm_reward
        elif self.llm_reward_mode == "multiplicative":
            return original_reward * (1.0 + self.llm_reward_weight * llm_reward)
        elif self.llm_reward_mode == "replace":
            return self.llm_reward_weight * llm_reward
        else:
            return original_reward
    
    def step(self, actions, add_noise=True):
        """
        Execute one step in the environment with LLM-enhanced reward.
        
        Args:
            actions: Actions for all agents
            add_noise: Whether to add noise to demand/PV (default: True)
            
        Returns:
            (reward, terminated, info) tuple where reward is the combined reward
        """
        # Execute step in wrapped environment
        original_reward, terminated, info = self.env.step(actions, add_noise=add_noise)
        
        # Store original reward
        self.last_original_reward = float(original_reward)
        
        # Get current observations for LLM reward calculation
        obs = self.env.get_obs()
        
        # Compute LLM reward
        llm_reward = self._compute_llm_reward(obs, actions, info)
        self.last_llm_reward = llm_reward
        
        # Combine rewards
        combined_reward = self._combine_rewards(original_reward, llm_reward)
        self.last_combined_reward = combined_reward
        
        # Add reward components to info for analysis
        info['original_reward'] = self.last_original_reward
        info['llm_reward'] = self.last_llm_reward
        info['combined_reward'] = combined_reward
        info['llm_reward_weight'] = self.llm_reward_weight
        info['llm_reward_mode'] = self.llm_reward_mode
        
        return combined_reward, terminated, info
    
    # Delegate all other methods to wrapped environment
    def reset(self, reset_time=True):
        """Reset the environment."""
        return self.env.reset(reset_time=reset_time)
    
    def manual_reset(self, day, hour, interval):
        """Manual reset with specific time."""
        return self.env.manual_reset(day, hour, interval)
    
    def get_obs(self):
        """Get observations for all agents."""
        return self.env.get_obs()
    
    def get_obs_agent(self, agent_id):
        """Get observation for specific agent."""
        return self.env.get_obs_agent(agent_id)
    
    def get_obs_size(self):
        """Get observation size."""
        return self.env.get_obs_size()
    
    def get_state(self):
        """Get global state."""
        return self.env.get_state()
    
    def get_state_size(self):
        """Get state size."""
        return self.env.get_state_size()
    
    def get_action(self):
        """Get random action."""
        return self.env.get_action()
    
    def get_total_actions(self):
        """Get total number of actions."""
        return self.env.get_total_actions()
    
    def get_avail_actions(self):
        """Get available actions for all agents."""
        return self.env.get_avail_actions()
    
    def get_avail_agent_actions(self, agent_id):
        """Get available actions for specific agent."""
        return self.env.get_avail_agent_actions(agent_id)
    
    def get_num_of_agents(self):
        """Get number of agents."""
        return self.env.get_num_of_agents()
    
    def get_stats(self):
        """Get environment statistics."""
        return self.env.get_stats()
    
    def get_agg_stats(self, stats):
        """Get aggregated statistics."""
        return self.env.get_agg_stats(stats)
    
    def get_env_info(self):
        """Get environment information."""
        return self.env.get_env_info()
    
    def render(self, mode="human"):
        """Render the environment."""
        if hasattr(self.env, 'render'):
            return self.env.render(mode=mode)
    
    def close(self):
        """Close the environment."""
        if hasattr(self.env, 'close'):
            self.env.close()
    
    def seed(self, seed=None):
        """Set random seed."""
        if hasattr(self.env, 'seed'):
            return self.env.seed(seed)
    
    def save_replay(self):
        """Save replay."""
        if hasattr(self.env, 'save_replay'):
            return self.env.save_replay()


# Example usage and helper functions
def create_llm_reward_wrapper(
    env: MultiAgentEnv,
    llm_reward_function: Optional[Callable] = None,
    **wrapper_kwargs
) -> LLMRewardWrapper:
    """
    Factory function to create LLM Reward Wrapper.
    
    Args:
        env: VoltageControl environment instance
        llm_reward_function: Optional LLM reward function
        **wrapper_kwargs: Additional arguments for LLMRewardWrapper
        
    Returns:
        Wrapped environment instance
    """
    return LLMRewardWrapper(env, calculate_llm_reward=llm_reward_function, **wrapper_kwargs)


# Example LLM reward function template
def example_llm_reward_function(obs, action, info) -> float:
    """
    Example template for LLM reward function.
    
    This function should be replaced with your actual LLM-based reward calculation.
    
    Args:
        obs: List of agent observations
        action: Actions taken (numpy array)
        info: Info dictionary containing:
            - 'percentage_of_v_out_of_control': Percentage of buses outside voltage bounds
            - 'average_voltage_deviation': Average deviation from voltage reference
            - 'q_loss': Average reactive power loss
            - 'total_line_loss': Total line losses
            - Other environment-specific metrics
            
    Returns:
        Reward value (can be scalar, array, or list)
    """
    # Example: Simple reward based on voltage violations
    voltage_violation_penalty = -info.get('percentage_of_v_out_of_control', 0.0) * 10.0
    
    # Example: Reward for minimizing reactive power
    q_efficiency_bonus = -info.get('q_loss', 0.0) * 0.1
    
    return voltage_violation_penalty + q_efficiency_bonus

