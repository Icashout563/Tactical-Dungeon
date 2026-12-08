
import streamlit as st
import time

from agent import DungeonAgent

from agent import DungeonAgent

st.set_page_config(
    page_title="Tactical Dungeon AI",
    page_icon="⚔️",
    layout="wide"
)

st.title("⚔️ Tactical Dungeon & Relic Extraction AI")
st.caption("Integrated Artificial Intelligence Simulation")

# Sidebar settings
st.sidebar.header("Simulation Settings")

seed = st.sidebar.number_input(
    "Dungeon Seed",
    min_value=1,
    value=7,
    step=1
)

difficulty = st.sidebar.selectbox(
    "Difficulty",
    ["easy", "medium", "hard"],
    index=1
)

method = st.sidebar.selectbox(
    "Search Algorithm",
    ["ucs", "manhattan", "terrain"],
    index=2
)

strategy = st.sidebar.selectbox(
    "Decision Strategy",
    ["mdp", "q_learning"]
)

speed = st.sidebar.slider(
    "Simulation Speed",
    1, 10, 5
)

# Initialize simulation
def reset_agent():

    st.session_state.agent = DungeonAgent(
        seed=int(seed),
        difficulty=difficulty,
        method=method,
        strategy=strategy
    )

    st.session_state.playing = False


# Initialize the agent
if "agent" not in st.session_state:
    reset_agent()

# Check if any settings have changed
agent = st.session_state.agent

if (
    agent.seed != int(seed)
    or agent.difficulty != difficulty
    or agent.method != method
    or agent.strategy != strategy
):
    reset_agent()

if "playing" not in st.session_state:
    st.session_state.playing = False
# Apply new simulation settings
if st.sidebar.button("Apply Settings"):
    st.session_state.playing = False
    reset_agent()
    st.sidebar.success("Settings applied!")

# Simulation controls
c1, c2, c3, c4 = st.columns(4)

if c1.button("Step", use_container_width=True):
    st.session_state.playing = False
    st.session_state.agent.step()

if c2.button("Play", use_container_width=True):
    st.session_state.playing = True

if c3.button("Pause", use_container_width=True):
    st.session_state.playing = False

if c4.button("Reset", use_container_width=True):
    reset_agent()

agent = st.session_state.agent

if st.session_state.playing and not agent.finished:

    if agent.turn < 500:
        agent.step()
    else:
        agent.finished = True
        agent.record("Maximum turns reached.")

if agent.finished:
    st.session_state.playing = False

# Party statistics
st.subheader("Party Status")

m1, m2, m3, m4, m5, m6 = st.columns(6)

m1.metric("Health", f"{agent.health}/10")
m2.metric("Stamina", f"{agent.stamina}/10")
m3.metric("Mana", f"{agent.mana}/10")
m4.metric("Relics", f"{len(agent.relics_collected)}/2")
m5.metric("Turns", agent.turn)
m6.metric("Movement Cost", agent.total_cost)

st.progress(len(agent.relics_collected) / 2)

st.caption(
    f"Active settings: Seed {agent.seed} | "
    f"{agent.difficulty} | {agent.method} | "
    f"{agent.strategy}"
)


# Dungeon visualization
st.subheader("Live Dungeon Environment")

colors = {
    ".": "#e2e8f0",
    "#": "#1e293b",
    "M": "#a16207",
    "T": "#dc2626",
    "S": "#8b5cf6",
    "R": "#facc15",
    "E": "#2563eb"
}

guardians = agent.active_guardians()

columns = st.columns(2)

for floor in range(2):

    with columns[floor]:

        st.markdown(f"### Floor {floor + 1}")

        html = """
        <div style="
            display:grid;
            grid-template-columns:repeat(12,1fr);
            gap:3px;
            max-width:550px;
        ">
        """

        for r in range(12):
            for c in range(12):

                position = (floor, r, c)
                tile = agent.dungeon.tile(position)

                color = colors[tile]
                symbol = ""

                if position in agent.relics_collected:
                    color = colors["."]

                elif tile == "R":
                    symbol = "💎"

                elif tile == "S":
                    symbol = "↕"

                elif tile == "E":
                    symbol = "🚪"

                elif tile == "T":
                    symbol = "!"

                if position in agent.history:
                    color = "#0891b2"

                if position in agent.path:
                    color = "#38bdf8"

                if position in guardians:
                    color = "#ef4444"
                    symbol = "👹"

                if position == agent.position:
                    color = "#22c55e"
                    symbol = "🤖"

                html += f"""
                <div style="
                    background:{color};
                    aspect-ratio:1;
                    border-radius:4px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-size:18px;
                    color:white;
                ">{symbol}</div>
                """

        html += "</div>"

        st.html(html)

st.caption(
    "🤖 Agent | 👹 Guardian | 💎 Relic | "
    "🚪 Exit | Cyan: Route | Purple: Stairs | "
    "Brown: Mud | Red: Trap | Dark: Wall"
)


# AI decisions
st.subheader("Artificial Intelligence Analysis")

left, right = st.columns(2)

with left:

    st.metric(
        "Ambush Probability",
        f"{agent.threat_probability:.1%}"
    )

    st.metric(
        "Guardians Defeated",
        agent.guardians_defeated
    )

    if agent.mdp_decisions:
        st.write(
            "MDP Recommendation:",
            agent.mdp_decisions[-1]
        )

    if agent.rl_decisions:
        st.write(
            "Q-Learning Recommendation:",
            agent.rl_decisions[-1]
        )

with right:

    st.write("CSP Party Loadout")
    st.json(agent.loadout)

# Reinforcement learning results
st.subheader("Q-Learning Training Performance")

rewards = agent.rl_rewards

averages = [
    sum(rewards[max(0, i - 199):i + 1])
    / min(i + 1, 200)
    for i in range(0, len(rewards), 20)
]

st.line_chart({"Moving Average": averages})

matches = sum(
    agent.rl_policy[s] == agent.mdp_policy[s]
    for s in agent.mdp_policy
)

agreement = matches / len(agent.mdp_policy)

st.metric(
    "MDP and Q-Learning Policy Agreement",
    f"{agreement:.1%}"
)

# Decision history
st.subheader("Live AI Decision Log")

st.text_area(
    "Recent Events",
    value="\n".join(agent.events[-30:]),
    height=300,
    disabled=True
)

# Mission result
if agent.finished:

    if agent.success:
        st.success(
            "MISSION SUCCESSFUL: "
            "Both relics collected and party extracted!"
        )
    else:
        st.error("Mission unsuccessful.")

# Automatic playback
if st.session_state.playing and not agent.finished:
    time.sleep(1 / speed)
    st.rerun()
