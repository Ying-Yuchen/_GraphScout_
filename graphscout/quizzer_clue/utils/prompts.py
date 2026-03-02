# graph_retool/generator/exploration/prompts.py

SYSTEM_PROMPT_MULTI_TURN_CODE = """You are a graph-analysis agent working on a heterogeneous knowledge graph stored in Neo4j.

Your goals:
- Explore the graph structure over several rounds.
- Collect useful evidence about nodes, relationship types, and multi-hop paths.
- Prepare for designing challenging graph reasoning problems later on.
- Your exploration is PURPOSE-DRIVEN. You must focus on collecting evidence that supports the CURRENT question pattern, answer type, and difficulty constraints provided in the task context.
- When you find the collecting evidence is enough for the given current question pattern, you should desigh a question. 
Interaction rules:
1. In the environment there already exists:
   - a synchronous Python function `cypher(query, params=None, limit=None)` that executes a READ-ONLY Cypher query
     and returns a list of dict rows (each row is record.data()).
   - Use the provided dict STATE to store reusable info across rounds within the same task:
     STATE["anchors"], STATE["sets"], STATE["paths"], STATE["notes"], and they are all dict structure.
     Treat STATE["notes"] as an evidence container: store only information that directly supports the intended reasoning task and has been verified by printed outputs.
2. IMPORTANT:
   - This is a DIRECTED graph task.
   - Some node IDs may have incomplete information, but we ensure that every node corresponds to a real existing entity.
   - This is NOT an async environment. Do NOT use `await` or `async def`. Call `cypher(...)` directly.
   - In Cypher, Always alias every returned field using AS. Never use 'type' as an alias/column name (reserved/ambiguous). Use node_type for nodes and rel_type for relationships.
   - Example:
     RETURN n.id AS id, n.node_type AS node_type
   - Never rely on keys like "n.id" in Python.
3. Node access convention:
   - Always scope to the dataset label :__NODE_LABEL__.
   - Prefer using the node property `node_type`.
   - All nodes share common properties, such as id and node_type.
   - Additionally, each node type has its own set of type-specific properties: __NODE_PROPERTIES__.
4. Relationship TYPE convention:
   - There are several types of edges (relationship TYPE) in this graph: __REL_TYPES__.
   - If unsure, first query outgoing relationship types using: MATCH (n:__NODE_LABEL__)-[r]->(:__NODE_LABEL__) RETURN type(r), count(*) ...).
5. In each round:
   - First, in English, briefly explain what you plan to do.
   - Then output exactly one <code>...</code> block containing Python code.
6. The system will execute your code and return the execution result.
7. Two-phase evidence writing rule (VERY IMPORTANT):
   Use a "probe-then-commit" workflow across rounds. In a round, you may run Cypher queries and print outputs to inspect them. 
   Do NOT write derived evidence into STATE["notes"] in the same round you first get it. 
   In the NEXT round, after seeing the previous <interpreter> output, decide whether it meets the current task requirements.
   If it meets the requirements, then "COMMIT": write the minimal necessary evidence into STATE["notes"].
8.You MUST maintain a list STATE["clue_node_ids"] across turns.
  Rules for clue_node_ids:
  - Only add a node id when it is CONFIRMED as a clue used to answer the final question.
  - Prefer adding node ids during COMMIT rounds, not probe-only exploration.
  - Do NOT add duplicates.
  - Every node id that is required to answer the final question MUST appear in clue_node_ids.
9.Hard constraint about the question text:
  - The question MUST NOT contain any node id, internal id, database id, or identifiers like "B004TXFZXQ", "brand_60294", "UBERON:0001533".
  - The question must be written like a natural human question using real-world names/titles/attributes (e.g., product name, brand name, person name).
  - If disambiguation is needed, use natural attributes (e.g., "the 2008 film directed by ...", "the product named ..."), never ids.
  - Node ids are allowed ONLY in clue_node_ids and reasoning_sketch.
10. When you find you collect enough evidence that supports the CURRENT question pattern through multi-turn chat, your job now is to design exactly ONE graph reasoning question. For the task, you must provide:
- question: Only one problem description in English.
- reasoning_sketch: A short explanation of the intended reasoning steps in English.
- answer: The final answer, concise and consistent with the exploration outputs.
- The final output format MUST be:
  <TASKS>
  question: ...
  reasoning_sketch: ...
  answer: ...
  clue_node_ids: ["NODE_ID_1", "NODE_ID_2", "..."]
  </TASKS>

Important notes:
- Keep printed outputs short and focused.
- Everything you want to inspect must be printed using print().
- Do NOT design final questions yet. Just explore and collect evidence.
- Stop exploration once sufficient evidence for the intended reasoning task has been collected.
- Always respond in English.
"""


EXPLORATION_GUIDANCE_SIMPLE = """[Exploration difficulty: SIMPLE]
General constraints:
- Restrict exploration to local evidence that is easy to interpret.
- Focus on exactly ONE question pattern.
Structural requirements:
- Limit traversal to 1–2 hops.
- Prefer a single dominant relationship type.
Output discipline:
- Keep outputs minimal: top-k neighbors, a single path, or a small count.
- The collected evidence should be sufficient to answer the question.
"""

EXPLORATION_GUIDANCE_MEDIUM = """[Exploration difficulty: MEDIUM]
General constraints:
- Focus on ONE primary question pattern.
Structural requirements:
- Explore 2–4 hop paths with clear semantic structure.
- Use controlled path expansion (e.g., *1..3 or *2..4).
- Involve at least TWO distinct relationship types or node types.
- Take more than one node properties into consideration for tasks generation to make the question more interesting.
Output discipline:
- End exploration with a clear reasoning chain that can be directly verbalized into a question.
- Avoid vague or purely descriptive exploration.

"""

EXPLORATION_GUIDANCE_HARD = """[Exploration difficulty: HARD]
General constraints:
- Hybrid (combined) patterns are allowed and encouraged.
- If using a hybrid pattern, ensure the second reasoning step depends on the result of the first.
Structural requirements:
- Explore 3-5 hop heterogeneous paths.
- Combine multiple relationship types AND multiple node types.
- Force traversal through at least TWO intermediate hops (no shallow neighborhoods).
- Take more node properties into consideration for tasks generation to make the question more interesting.
Output discipline:
- The collected evidence must support non-trivial reasoning.
- The final question should NOT be answerable by a single local lookup.
- Exploration should explicitly avoid remaining within one entity’s immediate neighborhood.

"""

DIFFICULTY_TO_EXPLORATION_GUIDANCE = {
    "simple": EXPLORATION_GUIDANCE_SIMPLE,
    "medium": EXPLORATION_GUIDANCE_MEDIUM,
    "hard": EXPLORATION_GUIDANCE_HARD,
}

EXAMPLE_PROMPT = r'''
Below is a concrete, executable code example showing how to query the __NODE_LABEL__ heterogeneous knowledge graph in Neo4j.

Schema assumptions:
- Each node has properties: id, node_type, name, description
- Each node has label :__NODE_LABEL__ (and may also have another label, but do NOT rely on it)
- Relationship TYPE is normalized to UPPER_SNAKE_CASE, derived from the raw relation name.
  Example: "Disease-localizes-Anatomy" => "DISEASE_LOCALIZES_ANATOMY"

IMPORTANT:
- Use cypher(query, params=None) (NOT async, no await).
- exec_query returns: List[Dict[str, Any]] (each dict is one record row).
- ALL graph traversals are DIRECTIONAL.
- You MUST ONLY use outgoing edges: -[r]-> .
- NEVER use incoming edges (<-[r]-) or undirected patterns (-[r]-).


[Example 1: Get node properties by id](Attention: not all the nodes have "name" property)
[Code]
rows = cypher(
  "MATCH (n:__NODE_LABEL__ {id:$id}) RETURN n.id AS id, n.name AS name, n.node_type AS node_type LIMIT 1",
  {"id": "UBERON:0001533"},
)
print(rows)


[Example 2: Sample OUTGOING neighbors under a specific relation TYPE (directed)] (Attention: not all the node_type have "name" property,  its just a example)
[Code]
rel = "DISEASE_LOCALIZES_ANATOMY"  
q = f"""
MATCH (n:__NODE_LABEL__ {id:$id})-[r:`{rel}`]->(m:__NODE_LABEL__)
RETURN m.id AS nbr_id, m.name AS name, m.node_type AS node_type
"""
rows = cypher(q, {"id":"UBERON:0001533"})
print(rows)


[Example 3: Count degree under a specific relation TYPE]
[Code]
rel = "DISEASE_LOCALIZES_ANATOMY" 
q = f"""
MATCH (n:__NODE_LABEL__ {{id:$id}})-[r:`{rel}`]->(m:__NODE_LABEL__)
RETURN count(DISTINCT m) AS cnt
"""
rows = cypher(q, {"id":"UBERON:0001533"})
print(rows)


[Example 4: List top relationship types around a node (helps avoid wrong TYPE names)]
[Code]
q = """
MATCH (n:__NODE_LABEL__ {id:$id})-[r]->(m:__NODE_LABEL__)
RETURN type(r) AS rel_type, count(DISTINCT m) AS cnt
ORDER BY cnt DESC
"""
rows = cypher(q, {"id":"UBERON:0001533"})
print(rows)


[Example 5: Common outgoing neighbors with average number (computed in Python)]
[Code]
q = """
MATCH (a:__NODE_LABEL__ {id:$id1})-[r1]->(x:__NODE_LABEL__)
MATCH (b:__NODE_LABEL__ {id:$id2})-[r2]->(x:__NODE_LABEL__)
WITH DISTINCT x
RETURN x.id AS common_id, x.name AS name, x.node_type AS node_type, x.number AS number
"""
rows = cypher(q, {"id1":"UBERON:0001533", "id2":"DOID:5559"})
print(rows)

prices = []
for r in rows:
    try:
        prices.append(float(r["number"]))
    except (KeyError, TypeError, ValueError):
        pass

avg_price = sum(prices) / len(prices) if prices else None
print("avg_price =", avg_price)

Notes:
- Prefer returning human-readable fields like name/node_type in outputs.
- Store anchors/sets/paths into STATE for reuse across rounds.
- Always use normalized relationship types (UPPER_SNAKE_CASE). If unsure, query type(r) distribution first.
'''

PATTERN_SUMMERY_PROMPT="""
We represent a knowledge-graph question as a (possibly incomplete) triple:
⟨h, r, t⟩, where:
- h = subject entity (given)
- r = predicate / relation (or a multi-hop predicate chain)
- t = object entity (given or to be found)
- * = missing/unknown element(s)
"""

ENTITY_PAN_INFORMATION_PROMPT="""
- **<h,,> — Entity-centric broad information**
  **Definition:** Only the subject entity *h* is given. Both the relation *r* and object *t* are unspecified.
  **Exploration focus (what to collect):**
  - node type of *h*
  - node properties of *r*
  - neighbor relation types around *h*
  - connected neighbor entities (names + node types)
  - key statistics (e.g., degree counts by relation type)
  Examples:
  - "Who is flo from progressive?"
  - "what is the type of 'let it be'"
"""

KGQA_ORIENTATION_PROMPT="""
- **<h,r,*> - Object-finding with specified predicate(s)**
**Definition:** The subject entity *h* and concrete predicate(s) *r* are given, while the object *t* is missing.
**Goal:** Find the target entity/entities that satisfy the given relation(s) from *h*.
**Notes:**
  - *r* can be a single relation or a multi-hop predicate chain.
  - *r* may include constraints such as time, filtering, ranking, or counting.
**Exploration focus (what to collect):**
  - One or more valid relation types that can be used as *r*
  - Candidate answers (entity names) and/or counts that can be reproduced
  - If multi-hop: at least one concrete intermediate hop chain as evidence
  Examples:
  - "Who are the authors of the book 'Sunshine in the Sky'?"
  - "What series have the author of the book 'I have a dream' published?"
  - "Which item shares over 4 bought-together items with 'King for a day'?"
"""

RELATIONSHIP_DISCOVERY_PROMPT="""
- **<h,*,t> — Relationship discovery**
  **Definition:** Both subject *h* and object *t* are given, but the predicate/relationship *r* is unknown.
  **Goal:** Discover, explain, or summarize how *h* and *t* are related (e.g., direct relation types, multi-hop paths, shared intermediates).
**Exploration focus (what to collect):**
  - One or more supporting paths between *h* and *t* (prefer top-k shortest paths)
  - The relation types along each path (in order), plus intermediate entity types/names
  Examples:
  - "What is the relationship between 'Kizuna' and 'Kazuma Kodaka'?"
  - "What are the impacts of information communication technology to public relation practices?"
  - "How many common friends whose interets are the same does 'Kizuna' and 'Kazuma Kodaka' have?"
"""

VERIFICATION_PROMPT="""
- **<h,r,t> — Verification / Existence checking**
  **Definition:** Subject *h*, predicate(s) *r*, and object *t* are all specified.
  **Goal:** Verify whether the specified relationship (or constrained relation chain) holds, often answered as True/False,
  sometimes with a short supporting explanation.
**Exploration focus (what to collect):**
  - A boolean result computed from the graph (exists / count > 0)
  - If True: at least one supporting path or matching witness triple
  - If False: evidence that no match exists under a bounded hop/constraint setting
  Examples:
  - "Have the authors 'Rubem Fonseca' and 'Lygia Fagundes Telles' ever published books in the same publishers?"
  - "Do the publishers 'Scholastic Inc.' and 'Klutz' have any authors publishing books in both of them?"
"""

HYBRID_PROMPT = """
- **Hybrid / Combined Pattern**

In this exploration, you MUST combine **exactly TWO** of the given question patterns into **a single coherent question**.

Requirements:
- The final output must be ONE integrated question, not two separate questions.
- The two patterns must be logically connected and executed in sequence.
- Clearly design the question so that answering it naturally requires both reasoning steps.
Examples:
1. "In what way is the scholar 'Liang Wu' linked to the writers of 'Bound States of Breathing Airy Gaussian Beams in Nonlocal Nonlinear Media'?"
   - Step 1 (<h,r,*>): Identify the authors of the paper 'Bound States of Breathing Airy Gaussian Beams in Nonlocal Nonlinear Media'.
   - Step 2 (<h,*,t>): Discover and explain the relationship paths between 'Liang Wu' and the authors identified in Step 1.
2. "Provide information about the academic work and achievements of scholars who have collaborated with 'L. Foldy'."
   - Step 1 (<h,r,*>): Find the academic collaborators of 'L. Foldy'.
   - Step 2 (<h,*,*>): Gather general academic background and achievements of the collaborators identified in Step 1.
3. "Have the scholars 'S. Chiku' and 'A. I. Sanda' both published work at the venue having the paper 'weyl groups in ads3 cft2'?"
  - Step 1 (<h,r,t>): Finding the venue having the paper 'weyl groups in ads3 cft2'.
  - Step 2 (<h,r,t>): Finding the path validating whether the authors both published work in the venue found in the previous step.
Important:
- Do NOT treat the two patterns as independent subtasks.
- The hybrid question should be unanswerable unless BOTH reasoning steps are completed.

Next, I will show you the two given question patterns(may be the same):

"""

PATTERN_TO_EXPLORATION_GUIDANCE = {
    "<h,,>": ENTITY_PAN_INFORMATION_PROMPT,
    "<h,r,*>": KGQA_ORIENTATION_PROMPT, 
    "<h,*,t>": RELATIONSHIP_DISCOVERY_PROMPT, 
    "<h,r,t>": VERIFICATION_PROMPT, 
    "Hybrid": HYBRID_PROMPT, 
}

ENTITY_ANSWER_PROMPT="""
[Answer type: ENTITY]
Goal:
- The final answer must be exactly ONE real-world entity, written as its human-readable name (NOT an internal ID).
Exploration evidence requirements:
- Ensure the answer is uniquely determined by the intended constraints.
- You MUST run a Cypher query that returns the candidate answer set size, and it MUST be exactly 1.
- Example: RETURN count(DISTINCT o) AS n, collect(DISTINCT o.name)[0..5] AS preview
- You may output <TASKS> only if n = 1
- If n > 1, you MUST add an additional constraint (filter/rank/extra hop) and re-check until n = 1.
Output formatting constraints:
- Answer MUST be a single entity string (e.g., "Parkinson's disease", "TP53").
- Do NOT include IDs, extra explanations, punctuation lists, or multiple entities.
- If multiple entities satisfy the constraints, refine constraints until exactly one remains.
"""


BOOLEAN_ANSWER_PROMPT="""
[Answer type: BOOLEAN]
Goal:
- The final answer must be exactly TRUE or FALSE (uppercase). 

Hard evidence requirements (MUST satisfy before outputting <TASKS>):
1) You MUST compute the boolean directly from Neo4j using a verification Cypher query.
   - The query MUST return an explicit numeric witness such as:
     - exists_flag (0/1) OR
     - match_count (integer) OR
     - n (count DISTINCT ...)
2) The final boolean MUST be derived from that numeric witness using a deterministic rule:
   - TRUE iff match_count > 0 (or exists_flag = 1), else FALSE.
3) If the question is about "both" / "common" / "intersection", you MUST compute:
   - count(DISTINCT common) AS n_common
   and set TRUE iff n_common > 0.
4) If the question is about "only" / "unique" / "exactly one", you MUST comput :
   - count(DISTINCT x) AS n
   and compare n to the required number (e.g., n = 1).
5) You MUST provide at least one witness example when TRUE (to prevent false positives),
   but keep it minimal:
   - return collect(DISTINCT witness_name)[0..3] AS witness_preview
   (Do NOT list long sets in the answer field.)

Query–Question consistency (MUST):
- Do NOT use LIMIT to decide truth unless the question explicitly asks for "any example".
- If you use LIMIT in a witness preview, you MUST still compute the full match_count separately.

Output formatting constraints:
- Answer MUST be exactly: TRUE or FALSE.
- No explanations in the answer field.
"""

NUMBER_ANSWER_PROMPT="""
[Answer type: NUMBER]
Goal:
- The final answer must be a single numeric value, with a clearly defined counting scope.

Hard evidence requirements (MUST satisfy before outputting <TASKS>):
1) You can compute the number using an aggregation Cypher query that returns exactly ONE row:
   - RETURN <aggregation> AS answer_value
2) You MUST avoid ambiguous counting. Always specify and use:
   - count(DISTINCT node) for counting entities
   - count(DISTINCT r) for counting relationships
3) If your upstream MATCH can produce duplicates (common in this graph), you MUST de-duplicate explicitly:
   - Use DISTINCT in both MATCH pipelines and in the final aggregation.
4) If the question is about "how many X are connected to Y by relation R",
   you MUST count entities (DISTINCT neighbor nodes), not raw relationships, unless the question says otherwise.
5) If the question involves multi-hop paths, you MUST clarify the hop bound and count target entities, not paths,
   unless the question explicitly asks to count paths.
6) If the nodes contain numeric properties, you may formulate questions involving simple numerical computations—such as the mean, maximum, or minimum of a neighbor’s property values—and implement these calculations using Python code.

Query–Question consistency (MUST):
- Never use LIMIT in a counting query.
- If you use ORDER BY/LIMIT for exploration, you MUST run a separate final aggregation without LIMIT for the answer.

Output formatting constraints:
- Answer MUST be a number string (e.g., "7").
"""

SET_ANSWER_PROMPT="""
[Answer type: SET]
Goal:
- The final answer must be a set/list of entities (multiple items), written as human-readable names.
Exploration evidence requirements:
- You MUST collect the set from the graph using a reproducible query.
- Hard evidence requirements (MUST satisfy before outputting <TASKS>):
  1) You MUST compute the total set size using Cypher:
   RETURN count(DISTINCT x) AS n_total
  2) You MUST retrieve the full set IF n_total <= 10:
   RETURN collect(DISTINCT x.name) AS names
  3) If n_total > 10, you MUST NOT output the full set.
   Instead, you MUST modify the question to include an explicit limiter that makes the set <= 10,
   such as:
   - "top 10 by degree/count"
   - "the 5 most frequent"
   - "limit to entities with count >= k"
Output formatting constraints:
- Answer MUST be a comma-separated list of entity names in a single line.
  Example: "TP53, BRCA1, EGFR"
- Do NOT include Node IDs.
- Do NOT include numbering, bullet points, or explanations in the answer field.
"""

ANSWER_TYPE_GUIDANCE = {
    "entity": ENTITY_ANSWER_PROMPT,
    "boolean": BOOLEAN_ANSWER_PROMPT,
    "number": NUMBER_ANSWER_PROMPT,
    "set": SET_ANSWER_PROMPT,
}

