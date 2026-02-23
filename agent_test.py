import pandas as pd
from agents.data_agent import DataAgent
from agents.risk_agent import RiskAgent
from agents.strategy_agent import StrategyAgent
from agents.orchestrator_agent import OrchestratorAgent

df = pd.read_csv("data/raw/your_dataset.csv")
target_col = "target"

data_agent = DataAgent()
risk_agent = RiskAgent()
strategy_agent = StrategyAgent()
orchestrator = OrchestratorAgent()

data_out = data_agent.run(df, target_col)
risk_out = risk_agent.run(data_out["profile"])
strategy_out = strategy_agent.run(risk_out["risks"])

final_decision = orchestrator.decide(
    data_out, risk_out, strategy_out
)

print("\nFINAL AGENT DECISION")
print(final_decision)
