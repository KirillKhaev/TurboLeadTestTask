from turbo_lead_agent.graph import graph

def main():
    config = {"configurable": {"thread_id": "demo"}}

    print("Пиши вопросы. Выход: Ctrl+C\n")
    while True:
        q = input("Ты: ").strip()
        if not q:
            continue
        result = graph.invoke({"messages": [("human", q)]}, config=config)
        print("Бот:", result["messages"][-1].content, "\n")

if __name__ == "__main__":
    main()
    