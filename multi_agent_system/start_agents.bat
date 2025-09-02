@echo off
echo Starting Redis Server...
start cmd /k "redis-server"

timeout /t 2 >nul

echo Starting Concept Agent...
start cmd /k "cd /d %CD% && python agents/concept_agent.py"

echo Starting Similarity Agent...
start cmd /k "cd /d %CD% && python agents/similarity_agent.py"

echo Starting Relation Agent...
start cmd /k "cd /d %CD% && python agents/relation_agent.py"

echo Starting Goal Prediction Agent...
start cmd /k "cd /d %CD% && python agents/goal_prediction_agent.py"

echo Starting Contradiction Agent...
start cmd /k "cd /d %CD% && python agents/contradiction_agent.py"

echo Starting Coordinator Agent...
start cmd /k "cd /d %CD% && python agents/coordinator_agent.py"

echo Starting Verifier Agent...
start cmd /k "cd /d %CD% && python agents/verifier_agent.py"

echo Starting Debater Agent...
start cmd /k "cd /d %CD% && python agents/debater_agent.py"

echo Starting Response Agent...
start cmd /k "cd /d %CD% && python agents/response_agent.py"

timeout /t 1 >nul

echo Ready to accept input...
start cmd /k "cd /d %CD% && python send_input.py"
