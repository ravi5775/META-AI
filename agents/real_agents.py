import os
try:
    from crewai import Agent, Task, Crew, Process
    from langchain_openai import ChatOpenAI
    from langchain.tools import tool
    AGENTS_AVAILABLE = True
except (ImportError, OSError) as e:
    AGENTS_AVAILABLE = False
    print(f"Warning: CrewAI/LangChain not available or failed to initialize: {e}")


# Initialize LLM
# Global instantiation removed to allow runtime env var pickup
# llm = ChatOpenAI(...) 

class MetaAIAgents:
    def __init__(self):
        # Instantiate LLM here to ensure it picks up the latest environment variable
        # even if the module is cached.
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.2,
            # Explicitly checking env var just in case, though ChatOpenAI does it automatically
            api_key=os.getenv("OPENAI_API_KEY") 
        )

    def data_scientist_agent(self):
        return Agent(
            role='Senior Data Scientist',
            goal='Analyze data patterns, quality, and statistical properties deeply.',
            backstory="""You are a veteran Data Scientist with 15 years of experience. 
            You excel at spotting subtle data quality issues, class imbalances, and 
            statistical anomalies that could derail ML models.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )

    def risk_analyst_agent(self):
        return Agent(
            role='AI Risk Officer',
            goal='Evaluate ML solutions for bias, instability, and compliance risks.',
            backstory="""You are a strict AI Risk Officer. You do not care about accuracy 
            as much as you care about safety, fairness, and robustness. You audit 
            strategies to ensure they are safe for deployment.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )

    def ml_engineer_agent(self):
        return Agent(
            role='Lead ML Engineer',
            goal='Design and implement optimal ML training strategies.',
            backstory="""You are a pragmatic ML Engineer. You know exactly which model 
            architectures work best for tabular data (XGBoost, LightGBM, Neural Nets) 
            and how to tune them. You prioritize F1-score and inference speed.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )

class MetaAITasks:
    def profile_data_task(self, agent, data_summary):
        return Task(
            description=f"""
            Analyze the following data profile summary:
            {data_summary}
            
            Identify:
            1. Data quality issues (missing values, outliers)
            2. Feature distributions (normal, skewed, multimodal)
            3. Class imbalance severity
            4. Potential leakage indicators
            
            Output a concise but technical Data Audit Report.
            """,
            agent=agent,
            expected_output="A detailed markdown report of data quality and statistical properties."
        )

    def assess_risk_task(self, agent, data_audit):
        return Task(
            description=f"""
            Review the Data Audit:
            {data_audit}
            
            Assess risks related to:
            1. Model Overfitting (given dataset size vs complexity)
            2. Bias/Fairness (imbalance issues)
            3. Stability (outlier impact)
            
            Recommend specific mitigation strategies (e.g., SMOTE, Stratified K-Fold).
            """,
            agent=agent,
            expected_output="A Risk Assessment Matrix with High/Medium/Low ratings and mitigations."
        )

    def design_strategy_task(self, agent, risk_assessment):
        return Task(
            description=f"""
            Based on the Risk Assessment:
            {risk_assessment}
            
            Propose a Robust Training Strategy:
            1. Select top 3 candidate models (justify why).
            2. Define validation strategy (e.g., 5-fold CV).
            3. Define primary optimization metric.
            
            Return a JSON-like structure with keys: "models", "validation", "metric".
            """,
            agent=agent,
            expected_output="A technical training strategy document with JSON configuration."
        )

    def critique_strategy_task(self, agent, strategy_doc):
        return Task(
            description=f"""
            CRITICAL REVIEW REQUIRED.
            Review the proposed Training Strategy:
            {strategy_doc}
            
            As the Risk Officer, relentlessly challenge this strategy.
            1. Does it adequately ignore the bias issues you found?
            2. Are the selected models too complex/opaque?
            3. IS IT SAFE?
            
            Output a "Critique Report" listing specific weaknesses and demands for change.
            """,
            agent=agent,
            expected_output="A critique report highlighting necessary changes for safety."
        )

    def consensus_task(self, agent, critique):
        return Task(
            description=f"""
            Review the Critique:
            {critique}
            
            Finalize the strategy. 
            - Accept valid criticism (e.g., adding a simpler model, changing validation metric).
            - Defend choices where necessary.
            - Produce the FINAL binding strategy.
            
            Output strictly the Final Strategy Document.
            """,
            agent=agent,
            expected_output="The final, approved strategy document."
        )

def run_meta_ai_crew(data_profile_str):
    if not AGENTS_AVAILABLE:
        return "Heuristic Fallback: ⚠️ **Agent Council Unavailable**: Dependencies (CrewAI/LangChain) failed to initialize. The system has automatically reverted to standard heuristic logic."

    try:
        agents = MetaAIAgents()
        # Pre-flight check for API key validity (simple check)
        if not os.getenv("OPENAI_API_KEY"):
             return "Heuristic Fallback: No API Key found."


        tasks = MetaAITasks()

        data_agent = agents.data_scientist_agent()
        risk_agent = agents.risk_analyst_agent()
        ml_agent = agents.ml_engineer_agent()

        t1 = tasks.profile_data_task(data_agent, data_profile_str)
        t2 = tasks.assess_risk_task(risk_agent, t1) # Depends on T1 implicitly via context
        t3 = tasks.design_strategy_task(ml_agent, t2)
        t4 = tasks.critique_strategy_task(risk_agent, t3) # Debate Round 1
        t5 = tasks.consensus_task(ml_agent, t4)           # Final Consensus

        crew = Crew(
            agents=[data_agent, risk_agent, ml_agent],
            tasks=[t1, t2, t3, t4, t5],
            verbose=True,
            process=Process.sequential,
        )

        result = crew.kickoff()
        
        # Construct Debate Trace
        # CrewAI Task objects store output after execution
        def get_out(task):
            if hasattr(task, 'output'):
                return str(task.output)
            return "N/A"

        trace = f"""
### 🏗️ Round 1: Initial Strategy
{get_out(t3)}

### 🛡️ Round 2: Risk Critique
{get_out(t4)}

### 🤝 Round 3: Final Consensus
{result}
"""
        return trace
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg or "insufficient_quota" in error_msg:
             return "Heuristic Fallback: ⚠️ **Agent Council Unavailable**: OpenAI API Quota Exceeded. The system has automatically reverted to standard heuristic logic."
        return f"⚠️ Agent Workflow Failed: {error_msg}. Using heuristics."
