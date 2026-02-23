import os
import json
from .real_agents import run_meta_ai_crew

class OrchestratorAgent:
    def __init__(self):
        self.use_agents = False
        if os.getenv("OPENAI_API_KEY"):
            self.use_agents = True

    def run_agentic_workflow(self, data_profile):
        """
        Runs the full CrewAI workflow if enabled.
        """
        if self.use_agents:
            print("[Orchestrator] Delegating to CrewAI Agents...")
            try:
                # Convert profile to string for the agents
                profile_str = json.dumps(data_profile, indent=2, default=str)
                crew_result = run_meta_ai_crew(profile_str)
                return crew_result
            except Exception as e:
                print(f"Agentic Workflow failed: {e}")
                return None
        else:
            print("[Orchestrator] Agents disabled (No API Key). Using heuristics.")
            return None

    def decide(self, data_out, risk_out, strategy_out, validation_out=None):
        # Simplified decision logic that unifies legacy and agent inputs if needed
        decision = {}
        trace = []
        
        # Simple heuristic fallback
        if risk_out.get("risks", {}).get("overfitting_risk") == "high":
            decision["final_decision"] = "ACCEPT_WITH_WARNINGS"
            decision["reason"] = "High overfitting risk detected."
            trace.append("Overfitting risk flagged as high.")
        else:
            decision["final_decision"] = "ACCEPT"
            decision["reason"] = "Risks within acceptable limits."
            trace.append("Risks within acceptable limits.")

        if validation_out and validation_out.get("warnings"):
            decision["final_decision"] = "ACCEPT_WITH_WARNINGS"
            decision["reason"] = "Data validation warnings detected."
            trace.append("Data validation warnings detected.")

        decision["trace"] = trace

        return decision

