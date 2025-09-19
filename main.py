from agents import Agent, Runner, trace
from connection import config
import asyncio

# -----------------------------
# POET AGENT
# -----------------------------
poet_agent = Agent(
    name='Poet Agent',
    instructions="""
        You are a poet agent.
        Your role is to generate a two-stanza poem or process an input poem.
        Poems can be lyric (emotional), narrative (storytelling), or dramatic (performance).

        ⚠️ Important:
        - Always return the poem as plain text only.
        - Do NOT return code, tool calls, or code blocks.
        - Keep output in natural poetic form only.
    """,
)

# -----------------------------
# LYRICAL AGENT
# -----------------------------
lyrical_agent = Agent(
    name='Lyrical Agent',
    instructions="""
        Analyze the poem's sound, rhythm, rhyme, and poetic devices
        (e.g., metaphor, alliteration, repetition). 
        Focus on the musical and emotional tone of the poem.
    """,
)

# -----------------------------
# NARRATIVE AGENT
# -----------------------------
narrative_agent = Agent(
    name='Narrative Agent',
    instructions="""
        Analyze the poem's story elements—narrator, 
        characters, setting, conflict, and plot. 
        Focus on how the poem tells a story.
    """,
)

# -----------------------------
# DRAMATIC AGENT
# -----------------------------
dramatic_agent = Agent(
    name='Dramatic Agent',
    instructions="""
        Analyze the dramatic voice, tone shifts, emotional intensity, 
        and monologue/dialogue style. 
        Focus on how the poem feels when spoken aloud.
    """,
)

# -----------------------------
# CUSTOM PARENT AGENT
# -----------------------------
class CustomParentAgent(Agent):

    async def run(self, input, config):
        # Step 1: Poet Agent se poem generate/process karna
        poet_output = await poet_agent.run(input, config)

        # Poem text saf karo (in case agent accidentally adds code symbols)
        poem_text = poet_output.output.strip()
        if poem_text.startswith("```"):
            poem_text = poem_text.strip("`")

        lowered = poem_text.lower()

        # Step 2: Decide kis agent ko dena hai
        if "dialogue" in lowered or "voice" in lowered or "stage" in lowered:
            next_agent = dramatic_agent
        elif "story" in lowered or "character" in lowered or "event" in lowered:
            next_agent = narrative_agent
        else:
            next_agent = lyrical_agent

        # Step 3: Analyzer agent se final output lena
        final_output = await next_agent.run(poem_text, config)

        return final_output


# -----------------------------
# PARENT ORCHESTRATOR
# -----------------------------
parent_agent = CustomParentAgent(
    name="Parent Poet Orchestrator",
    instructions="""
        You are the orchestrator agent for poetry tasks.
        When given a request or poem, first delegate to the poet agent 
        to generate or process poems.

        After receiving the poem, detect whether it's lyric, narrative, or dramatic poetry.
        Delegate the poem to the corresponding analyst agent for deeper analysis.

        If the type is unclear or multiple types apply, delegate to all analysts.
        If the query is unrelated to poetry, respond politely and do not delegate.
    """,
    handoffs=[poet_agent, lyrical_agent, narrative_agent, dramatic_agent]
)

# -----------------------------
# MAIN FUNCTION
# -----------------------------
async def main():
    with trace("Handoffs Homework Full Example"):
        poem_or_query = """
        The sun sets in crimson fire,
        My heart aches with lost desire.

        In silent shadows, I remain,
        Whispering dreams in falling rain.
        """
        result = await Runner.run(
            parent_agent,
            poem_or_query,
            run_config=config
        )
        print("--- Final Output ---")
        print(result.final_output)
        print("--- Last Agent ---")
        print(result.last_agent.name)


if __name__ == "__main__":
    asyncio.run(main())
