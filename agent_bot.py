import sys
from agents.orchestrator import AgentOrchestrator

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def main():
    print("Initializing Multi-Agent Chatbot...")
    orchestrator = AgentOrchestrator()
    chat_history = []
    
    while True:
        try:
            query = input("\nUser: ")
            if query.lower() in ['exit', 'quit']:
                break
            
            response = orchestrator.handle_request(query, chat_history)
            print(f"\nAgent: {response}")
            
            chat_history.append({"user": query, "agent": response})
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nSystem Error: {e}")
            # Optionally keep chat history intact, just notify user
            continue

if __name__ == "__main__":
    main()
