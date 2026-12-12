import asyncio
from agents.orchestrator import get_llm
from langchain_core.messages import HumanMessage

async def main():
    llm = get_llm()
    r = await llm.ainvoke([
        HumanMessage(content="Reply with exactly: LLM_TEST_OK")
    ])
    print("RESPONSE:", r.content)

asyncio.run(main())
