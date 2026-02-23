
import unittest
from unittest.mock import MagicMock
from agents.real_agents import MetaAITasks

class TestAgenticDebate(unittest.TestCase):
    def setUp(self):
        self.tasks = MetaAITasks()
        self.mock_agent = MagicMock()
        self.mock_agent.role = "Mock Risk Officer"

    def test_critique_task_structure(self):
        """
        Verify that the critique task is correctly structured to challenge the strategy.
        """
        strategy_doc = "{'model': 'DeepNeuralNet', 'reason': 'High Accuracy'}"
        
        task = self.tasks.critique_strategy_task(self.mock_agent, strategy_doc)
        
        # Check if the prompt contains key instructions
        description = task.description
        self.assertIn("CRITICAL REVIEW REQUIRED", description)
        self.assertIn("IS IT SAFE?", description)
        self.assertIn("Does it adequately ignore the bias issues", description)
        
        print("✅ Critique Task Structure Verified.")

    def test_consensus_task_structure(self):
        """
        Verify that the consensus task requires a final binding strategy.
        """
        critique = "Risk: Model is too opaque."
        
        task = self.tasks.consensus_task(self.mock_agent, critique)
        
        description = task.description
        self.assertIn("Finalize the strategy", description)
        self.assertIn("Produce the FINAL binding strategy", description)
        
        print("✅ Consensus Task Structure Verified.")

if __name__ == "__main__":
    unittest.main()
