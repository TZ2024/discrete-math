# app.py
# Streamlit app with a left sidebar menu.
# Section "Relations" presents a PreTeXt-style intro, examples, and exercises.
# Section "Interactive Explorer" provides full interactive tooling with witnesses and Hasse diagram.

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go

from relations_core import (
    from_tuples, from_table, from_adj_matrix, to_adj_matrix, to_dataframe,
    normalize_universe_from_relation,
    is_reflexive, is_symmetric, is_antisymmetric, is_transitive,
    is_equivalence, is_partial_order,
    missing_reflexive_pairs, symmetry_violations, antisymmetry_violations, transitivity_violations,
    to_digraph, hasse_edges_for_poset,
    gen_less_than, gen_divides, preset_examples
)

st.set_page_config(page_title="Discrete Math Explorer", layout="wide")

# ------------------------ Sidebar navigation ------------------------
st.sidebar.title("Topics")
section = st.sidebar.radio("Select a module:", ["Relations", "Further topics (coming soon)"])

# ------------------------ Helper: draw directed graph ------------------------
def draw_directed_graph(G: nx.DiGraph, title: str = "Directed Graph"):
    """Draw a directed graph using Plotly (spring layout)."""
    if len(G) == 0:
        st.info("Graph is empty.")
        return
    pos = nx.spring_layout(G, seed=42)

    edge_x, edge_y = [], []
    for (u, v) in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=1), hoverinfo="none"
    )

    node_x, node_y, node_text = [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x); node_y.append(y); node_text.append(str(node))
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=node_text, textposition="top center",
        hoverinfo="text",
        marker=dict(size=18, line_width=2)
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=title, showlegend=False, hovermode="closest",
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# ================ SECTION: Relations =====================
# =========================================================
if section == "Relations":
    st.title("Module: binary relations")

    # --- PreTeXt-style introduction (HTML in markdown) ---
    st.header("Introduction to binary relations")
    st.markdown(r"""
A binary relation (or just a relation) is a way of expressing a relationship between two sets. Mathematically, a binary relation
between two sets **A** and **B** is a subset of **R** of **A X B**. The term binary refers to the fact that the relation is a
subset of the Cartesian product of two sets. The two sets **A** and **B** may or may not be equal. For **a ∈ A** and **b ∈ B**, **(a,b)** is denoted by **aRb**.

    """, unsafe_allow_html=True)
    
    st.markdown(r"""
Suppose, for example, that **S** is the set of students at a university and **C** is the set of classes offered by
the university. The relation **E** between **s ∈ S** and **c ∈ C** indicates whether a student is enrolled in a given
class. Thus, **sEc** if student **s** is enrolled in class **c**. A student can be enrolled in more than one class, and a
class can have more than one student enrolled in it. If a student **s** is not currently taking any classes, then
no **c** exists such that **sEc**. Similarly, if a course **c** is not currently offered by the university, then no **s** exists
such that **sEc**.

    """, unsafe_allow_html=True)
    
    st.markdown(r"""
Let **R** be a relation from **A** to **B**  \(**R ⊆ A X B**).  

If **(a, b) ∈ R**, then we can write **aRb** to indicate that **a** is related to **b**.  

When **R** is a relation from **A** to **A**, we say that **R** is a relation on **A**.  
    """, unsafe_allow_html=True)
    
    # --- Examples with explanations ---
    st.header("Examples")
    st.markdown(r"""Relations from a set **A** to another set **B**""")
    # display set A ={a,b,c} and B = {1,2}
    st.latex(r"""
A = \{a, b, c\} \quad B = \{1, 2\}
    """)
    # create a matrix table 
# Define sets
A = ['a', 'b', 'c']
B = [1, 2]

# Cartesian product
cartesian_product = [(a, b) for a in A for b in B]

# Map A to x-coordinates
x_coords = [A.index(a) + 1 for a, b in cartesian_product]
y_coords = [b for a, b in cartesian_product]
labels = [f"({a}, {b})" for a, b in cartesian_product]

# Create scatter plot with Plotly
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=x_coords,
    y=y_coords,
    mode='markers+text',
    text=labels,
    textposition="top center",
    marker=dict(size=10, color='blue'),
    hovertemplate="Point: %{text}<extra></extra>"
))
for i in range(len(A)):
    fig.add_shape(
        type="line",
        x0=i+1, y0=0,
        x1=i+1, y1=max(B),
        line=dict(color="gray", width=1)
    )
# Set axis ticks and titles
# Set axis ticks and titles
fig.update_layout(
    xaxis=dict(
        tickmode='array',
        tickvals=[0, 1, 2, 3],      
        ticktext=['0'] + A,
        range=[0, 3.5],
        title="Set A (a, b, c)"
    ),
    yaxis=dict(
        tickmode='array',
        tickvals=[0, 1, 2],        
        range=[0, 2.5],
        title="Set B (1, 2)"
    ),
    title="Cartesian Product A X B",
    width=600,
    height=400
)

st.plotly_chart(fig, use_container_width=True)

#########################################

#st.markdown(r"""**R** = { (a,1), (c,1), (c,2) } is a relation from **A** to **B**""")
# Special points to highlight
R = [('a', 1), ('c', 1), ('c', 2)]    
# Separate normal and special points
x_normal, y_normal, labels_normal = [], [], []
x_special, y_special, labels_special = [], [], []

for (a, b), x, y, label in zip(cartesian_product, x_coords, y_coords, labels):
    if (a, b) in R:
        x_special.append(x)
        y_special.append(y)
        labels_special.append(label)
    else:
        x_normal.append(x)
        y_normal.append(y)
        labels_normal.append(label)

fig = go.Figure()

# Normal (blue) points
fig.add_trace(go.Scatter(
    x=x_normal, y=y_normal,
    mode='markers+text',
    text=labels_normal,
    textposition="top center",
    marker=dict(size=10, color='blue'),
    
    hovertemplate="Point: %{text}<extra></extra>"
))

# Special (green) points
fig.add_trace(go.Scatter(
    x=x_special, y=y_special,
    mode='markers+text',
    text=labels_special,
    textposition="top center",
    marker=dict(size=12, color='green', symbol="diamond"),
    
    hovertemplate="Special Point: %{text}<extra></extra>"
))

# fig.add_shape(
#         type="line",
#         x0=0, y0=0,
#         x1=0, y1=max(B),
#         line=dict(color="gray", width=1)
#     )
for i in range(len(A)):
    fig.add_shape(
        type="line",
        x0=i+1, y0=0,
        x1=i+1, y1=max(B),
        line=dict(color="gray", width=1)
    )

# Set axis ticks and titles
fig.update_layout(
    xaxis=dict(
        tickmode='array',
        tickvals=[0, 1, 2, 3],
        ticktext=['0'] + A,
        range=[0, 3.5],
        title="Set A ( a, b, c)"
    ),
    yaxis=dict(
        tickmode='array',
        tickvals=[0, 1, 2],
        range=[0, 2.5],
        title="Set B ( 1, 2)"
    ),
    title="R = { (a,1), (c,1), (c,2) } is a relation from A to B",
    width=600,
    height=400,
    showlegend=False
)

st.plotly_chart(fig, use_container_width=True)    
    
#########################################

#st.markdown(r"""**R** = { (a,1), (c,1), (c,2) } is a relation from **A** to **B**""")
# Special points to highlight
R = [('a', 1), ('b', 2), ('c', 2)]    
# Separate normal and special points
x_normal, y_normal, labels_normal = [], [], []
x_special, y_special, labels_special = [], [], []

for (a, b), x, y, label in zip(cartesian_product, x_coords, y_coords, labels):
    if (a, b) in R:
        x_special.append(x)
        y_special.append(y)
        labels_special.append(label)
    else:
        x_normal.append(x)
        y_normal.append(y)
        labels_normal.append(label)

fig = go.Figure()

# Normal (blue) points
fig.add_trace(go.Scatter(
    x=x_normal, y=y_normal,
    mode='markers+text',
    text=labels_normal,
    textposition="top center",
    marker=dict(size=10, color='blue'),
    
    hovertemplate="Point: %{text}<extra></extra>"
))

# Special (green) points
fig.add_trace(go.Scatter(
    x=x_special, y=y_special,
    mode='markers+text',
    text=labels_special,
    textposition="top center",
    marker=dict(size=12, color='green', symbol="diamond"),
    
    hovertemplate="Special Point: %{text}<extra></extra>"
))

for i in range(len(A)):
    fig.add_shape(
        type="line",
        x0=i+1, y0=0,
        x1=i+1, y1=max(B),
        line=dict(color="gray", width=1)
    )

# Set axis ticks and titles
fig.update_layout(
    xaxis=dict(
        tickmode='array',
        tickvals=[0, 1, 2, 3],
        ticktext=['0'] + A,
        range=[0, 3.5],
        title="Set A ( a, b, c)"
    ),
    yaxis=dict(
        tickmode='array',
        tickvals=[0, 1, 2],
        range=[0, 2.5],
        title="Set B ( 1, 2)"
    ),
    title="R = { (a,1), (b,2), (c,2) } is a relation from A to B",
    width=600,
    height=400,
    showlegend=False
)

st.plotly_chart(fig, use_container_width=True)        
    


    
