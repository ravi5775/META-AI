import os
import re

class ResultsChatbot:
    def __init__(self, report_path="meta_ai_report.txt"):
        self.report_path = report_path
        self.report_content = self._load_report()
        self.context = self._parse_report_context()

    def _load_report(self):
        if not os.path.exists(self.report_path):
            return "Report not found. Please run main.py first to generate results."
        with open(self.report_path, "r") as f:
            return f.read()

    def _parse_report_context(self):
        """Simple parser to extract key sections for context"""
        context = {}
        # Extract Accuracy/decision roughly
        if "ACCEPT" in self.report_content:
            context['decision'] = "ACCEPT"
        elif "REJECT" in self.report_content:
            context['decision'] = "REJECT"
        else:
            context['decision'] = "Unknown"
        
        return context

    def answer(self, question):
        """
        Main entry point. Tries Advanced AI first, falls back to Rules.
        """
        # 1. Try Advanced AI (Gemini/LLM)
        try:
            from chatbot.openai_agent import OpenAIAgent
            agent = OpenAIAgent()
            # Construct a system state wrapper for the agent
            system_state = {
                'final_decision': self.context.get('decision', 'N/A'),
                'reason': "extracted from report",
                'agent_trace': "N/A",
                'risks': "See report details"
            }
            response = agent.answer(question, system_state, self.report_content)
            
            # If response indicates failure, fall back
            if "Error" in response:
                # If OpenAI fails, we might want to know why, but for reliability we fall back
                raise Exception(response)
                
            return f"[Neural Interface]: {response}"
            
        except Exception as e:
            # 2. Fallback to Rule-Based
            # print(f"(Debug: AI Agent failed ({e}), switching to Robust Report Reader)")
            return self.rule_based_response(question)

    def rule_based_response(self, question):
        """
        Robust fallback that scans the report for keywords.
        """
        q = question.lower()
        content_lower = self.report_content.lower()
        
        response = "[Report Reader]: "
        found_something = False

        if "accuracy" in q or "performance" in q or "score" in q:
            # Extract evaluation results section
            match = re.search(r"4\. MODEL EVALUATION RESULTS\n(.*?)\n\n", self.report_content, re.DOTALL)
            if match:
                response += f"Here are the model performance metrics:\n{match.group(1)}\n"
                found_something = True

        if "risk" in q or "warning" in q:
            match = re.search(r"2\. IDENTIFIED RISKS\n(.*?)\n\n", self.report_content, re.DOTALL)
            if match:
                response += f"Identified Risks:\n{match.group(1)}\n"
                found_something = True
                
        if "decision" in q or "result" in q:
            match = re.search(r"6\. SELF-AUDIT & FINAL DECISION\n(.*?)\n", self.report_content, re.DOTALL)
            if match:
                response += f"Final System Decision:\n{match.group(1)}\n"
                found_something = True

        if not found_something:
            response += "I searched the report but couldn't find a direct answer to that specific question. You can ask about 'accuracy', 'risks', or 'decision'.\n\nFull Report Summary:\n" + self.report_content[:500] + "..."

        return response
