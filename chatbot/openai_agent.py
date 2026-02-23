
import os
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except (ImportError, OSError) as e:
    OPENAI_AVAILABLE = False
    print(f"Warning: OpenAI not available or failed to initialize: {e}")


class OpenAIAgent:
    def __init__(self):
        if not OPENAI_AVAILABLE:
            raise ValueError("OpenAI library is not available or failed to initialize.")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing OPENAI_API_KEY environment variable.")
        self.client = OpenAI(api_key=api_key)
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o")


    def answer(self, question, system_state, memory_context):
        """
        Generates a response using OpenAI.
        
        system_state: dict containing final_decision, reason, agent_trace, risks
        memory_context: str or dict containing retrieved knowledge
        """

        system_prompt = f"""
You are a Senior Meta-AI Reasoning Agent acting as a Lead ML Engineer.
Your goal is to explain the system's findings professionally, accurately, and concisely.

SYSTEM CONTEXT:
- Final Decision: {system_state.get('final_decision', 'N/A')}
- Primary Reason: {system_state.get('reason', 'N/A')}
- Risk Analysis: {system_state.get('risks', 'N/A')}
- Agent Deliberation Trace: 
{system_state.get('agent_trace', 'N/A')}

RETRIEVED MEMORY (RAG):
{memory_context}

INSTRUCTIONS:
- Answer the user's question based strictly on the provided context.
- If the answer is not in the context, use your general ML knowledge but mention it is a general answer.
- Be authoritative yet helpful.
- Do not make up metrics that are not in the context.
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question}
                ],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error gathering insights: {str(e)}"
